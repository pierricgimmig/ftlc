// MIT License, see LICENSE
// Copyright (c) 2026 Rysana, Inc.

// The pipelined front end.
//
// One thread used to run the front end's stages one after the other over the whole program: preprocess every
// unit, finish the tokens, take the attributes out, parse. Here a helper thread runs the first three, unit by
// unit, and the main thread parses a unit as soon as it and the unit after it are in.
//
// The sequential run numbers things as it goes: names, strings and tokens get the next free id. The parser's
// output depends on those numbers, so the pipelined run must number in the same order while two threads make
// things at once. Each stage numbers in a room of its own, laid out in the order the stages would have run:
//
//   names    [the raw lexer's] [preprocessor's] [finish's] [attributes'] [parser's ...]
//   strings  [the raw lexer's] [copies of file literals] [the preprocessor's own] [finish's] [parser's ...]
//   tokens   [library] [the user's, up to `limit`] [parser's ...]
//
// Inside a room the ids come in the order one thread gives them, so every id compares to every other as in
// the sequential run. A room that fills, a name met out of that order, a table the helper changes after the
// parser has read it, a diagnostic: each stops the pipelined run (support/pipeline.h), and the compiler
// starts again with the pipeline off. That is allowed only while nothing has been written.
//
// The helper keeps the preprocessor's world apart from the parser's: its LexResult (lxw), its interner, its
// diagnostic state, and the driver's ProgramFiles, which the preprocessor and the driver's include resolver
// go on filling as in the sequential run. The parser reads copies of those tables (PipeView). What a unit
// adds is copied into a PipeUnit and handed over under the one lock; the parsing thread copies it into its
// own tables (adopt). No table is shared.
//
// Two things keep the parser from seeing less than the one-thread run saw.
//
// Tokens. The parser's code looks ahead in many places, some of it to the end of the program. The room for
// the user's tokens is closed to reading and writing (mprotect) from the page of the last token taken to the
// room's end, so every user token the parser can read is one the helper has finished, and a read past them
// faults; the fault starts the compiler again (guard_fault). The parser parses a unit when the next unit can
// be read to its end.
//
// Facts of the whole program that are not tokens: flags of the lexer that the last unit may still set, and
// what a scan of all the tokens would find. Each is one of: known before the helper starts (a hint read off
// the raw text, checked against what the units turn out to have: a difference starts the compiler again);
// not needed before the whole program is in (merged in make_whole); asked for where it matters, and the
// parser then waits for the whole program (pipeline_finish, pipe_check); or a reason to stop (check_facts).

#include <condition_variable>
#include <pthread.h>
#if defined(__linux__)
#include <signal.h>
#include <sys/mman.h>
#include <sys/prctl.h>
#include <sys/resource.h>
#include <unistd.h>
#endif

#include "front/libimage.h"
#include "front/parser.h"
#include "front/pipeline.h"

namespace Ftl {

namespace {

struct PipeName {
    u32 id;
    u64 hash;
    StringView text;
};

// What a unit adds to the program, as the helper hands it over.
struct PipeUnit {
    usize tok_end = 0;
    bool exc = false;
    // The unit has 'operator new' or 'operator delete' outside every brace but a linkage block's: what
    // Parser::predeclare_alloc_ops finds in a unit after the one it scans from.
    bool alloc_top = false;
    Vec<PipeName> names;
    Vec<Pair<u32, String>> strings;
    Vec<LexResult::AttrRec> attrs;
    Vec<String> attr_texts;
    Vec<SrcLoc> macro_at;
    Vec<PipePragma> pragmas;
    Vec<LineMapEntry> map;
    Vec<Pair<u32, u32>> line_alias, line_reads, order;
    Vec<u32> unit_lines;
    Vec<u8> main_lines;
    Vec<Vec<u32>> read_sets, exact_reads, read_after;
};

// The parser's copies of the tables of ProgramFiles that it and the diagnostics read.
struct PipeView {
    Vec<LineMapEntry> map;
    Vec<Pair<u32, u32>> line_alias, line_reads, order;
    Vec<u32> unit_lines;
    Vec<u8> main_lines;
    Vec<Vec<u32>> read_sets, exact_reads, read_after;
};

constexpr usize pipe_stack_bytes = usize{256} << 20;
// Starting the pipeline costs the parsing thread about five milliseconds whatever the program's size (a
// second set of the lexer's tables, a child process that says the compiler can start again, the rooms), and
// a helper that has little to preprocess takes about twice the time one thread takes for it. What there is
// to gain is at most the preprocessor's time, which is not known before it has run. What the driver's plan
// shows is how many times a unit reads a header (pipe_header_reads), and the preprocessor's time for one
// such read is 3 to 8 microseconds in some programs and 30 to 60 in others (the ones whose headers depend
// on many macros). Below this count the first kind was up to 11 ms slower pipelined, in the programs
// measured, and the second kind up to 60 ms faster; the count does not tell them apart, and it is set so
// that none is slower: a program with fewer header reads is left to the sequential front end.
constexpr usize pipe_min_header_reads = 2048;

template <class T> void take_tail(Vec<T>& to, const Vec<T>& from, usize& seen) {
    to.assign(from.begin() + isize(seen), from.end());
    seen = from.size();
}

}

namespace {

// Test hooks, read once from FTLC_PIPELINE_TEST (words separated by commas): `slow-helper=N` and
// `slow-parser=N` make that thread sleep N microseconds at each unit, so that the other runs ahead;
// `rooms=N` makes every room N times its size and `rooms=0` makes them too small for most programs;
// `scan=1` makes the parser read one token past the ones it may read (the guard must then start the compiler again);
// `min=N` takes programs whose units read headers N times or more (in place of pipe_min_header_reads: the
// tests' programs are small).
// (Two more variables, read in support/support.cpp: FTLC_PIPELINE_LOG names a file that gets one line per event
// of the pipeline, and FTLC_PIPELINE_SELF names this program where an emulator hides it, see pipeline_can_restart.)
struct PipeTest {
    unsigned slow_helper = 0, slow_parser = 0;
    int rooms = 1;
    bool scan = false;
    long min = -1;
};
const PipeTest& pipe_test() {
    static const PipeTest t = [] {
        PipeTest r;
        const char* v = std::getenv("FTLC_PIPELINE_TEST");
        for (StringView rest = v ? v : ""; !rest.empty();) {
            usize c = rest.find(',');
            StringView w = rest.substr(0, c);
            rest = c == StringView::npos ? StringView() : rest.substr(c + 1);
            usize eq = w.find('=');
            if (eq == StringView::npos) continue;
            int n = std::atoi(String(w.substr(eq + 1)).c_str());
            if (w.substr(0, eq) == "slow-helper") r.slow_helper = unsigned(n);
            if (w.substr(0, eq) == "slow-parser") r.slow_parser = unsigned(n);
            if (w.substr(0, eq) == "rooms") r.rooms = n;
            if (w.substr(0, eq) == "scan") r.scan = n != 0;
            if (w.substr(0, eq) == "min") r.min = n;
        }
        return r;
    }();
    return t;
}
void pipe_test_sleep(unsigned usec) {
    if (!usec) [[likely]] return;
    timespec ts{time_t(usec / 1000000), long(usec % 1000000) * 1000};
    nanosleep(&ts, nullptr);
}

}

// A word that sets the parser's contract_words_ (Parser::contract_word).
inline bool pipe_contract_word(u32 s) {
    return s - S_contract_assert <= S_pre - S_contract_assert && s != S_handle_contract_violation;
}

struct Pipeline {
    // Set before the helper starts, read by both threads after.
    LexResult* lx = nullptr;
    ProgramFiles* plan = nullptr;
    usize user_start = 0, limit = 0;
    u32 strings_from = 0, n_strings = 0;
    u32 copied_room = 0, other_room = 0, finish_room = 0;
    u32 names_from = 0, names_end = 0;
    u8 words = 0;
    Vec<Token> raw;
    Vec<TokenBytes> store;
    TokenSpan in{nullptr, 0};
    bool has_lib = false, providers = false, keep_raw = false;
    const Token* pub_base = nullptr;

    // The helper's.
    LexResult lxw, lxf, at_start;
    Interner names;
    Interner::Room room_pp, room_fin, room_strip;
    LibraryLoad lib;
    void* diag = nullptr;
    LexThread opts{};
    Preprocessor* pp = nullptr;
    FinishCarry carry;
    Vec<PipePragma> pragmas;
    Vec<u32> w2f;
    usize copied_seen = 0;
    u32 next_copied = 0, next_other = 0;
    Vec<Pair<u32, u32>> order_sorted;
    usize order_seen = 0;
    Vec<Token> pub;
    Vec<LexResult::AttrRec> pub_attrs;
    usize pub_end = 0;
    usize attrs_seen = 0, texts_seen = 0, macro_seen = 0, map_seen = 0, alias_seen = 0, reads_seen = 0,
          order_given = 0, lines_seen = 0, ml_seen = 0, sets_seen = 0, strings_seen = 0;
    u32 pp_seen = 0, fin_seen = 0, strip_seen = 0, copied_given = 0, other_given = 0;
    bool exc_found = false;
    // late_includes: the headers named at the start, sorted (made when the first is found late), and how much of
    // the preprocessor's list has been looked at.
    Vec<StringView> named_at_start;
    usize includes_seen = 0;
    // The parser's contract_words_: what the raw text said before the helper started, and what the units have
    // (the helper's until it has ended).
    bool contract_hint = false, contract_found = false;
    // The lexer's alloc_op ('operator new' or 'operator delete' in a unit): whether the raw text has one, and
    // whether it has one that looks to be outside every brace (then the parser waits for the whole program
    // before its scan for them, pipeline_alloc_scan).
    bool alloc_hint = false, alloc_top_hint = false;
    StripFeed feed;

    // Both threads', under `m`.
    std::mutex m;
    std::condition_variable cv;
    Vec<PipeUnit> ready;
    bool done = false;

    // The parsing thread's.
    pthread_t thread{};
    Vec<usize> ends;
    usize attr_split = 0;
    PipeView view;
    const Vec<LineMapEntry>* real_map = nullptr;
    bool whole = false, exc = false, joined = false, started = false;
    u32 names_mark = 0;
    usize end = 0;
    PipeWhole on_whole;
    void (*after_lex)(void*) = nullptr;
    void* after_arg = nullptr;
    UnorderedSet<u64> misses;
    Vec<u64> scanned;
    bool any_scanned = false;
    Vec<LibraryAsk> asks;
    u8 std_hint = 0;
    bool std_asked = false;
    Vec<u32> std_marks;
    Vec<Token> std_then;
    // The guard. The parser's code scans forward in places, some of it to the end of the program; a scan that
    // ran into tokens not yet taken would read an empty room and take it for the end. So the room for the
    // units' tokens is closed (no access) from the page of the end of the last token taken to the room's end:
    // every token the parser can read there has been taken and is final, and a read past them faults, which
    // starts the compiler again (guard_fault). `readable` is the first token that is not wholly open.
    char *guard_lo = nullptr, *guard_hi = nullptr, *guard_first = nullptr;
    usize readable = 0;
    // Each unit taken: PipeUnit::alloc_top. alloc_scanned: the parser has scanned the units it could read
    // for those operators, and no later unit may have one.
    Vec<u8> unit_alloc;
    bool alloc_scanned = false, alloc_found = false;

    // ---- the helper thread

    [[noreturn]] static void stop(const char* why) { pipe_stop(why); }

    // The strings the preprocessor made in this unit get their final ids (Preprocessor::order_unit_strings
    // does it for the whole program at once): the copies of the literals of the files read, in the order of
    // reading, then the others in the order of making. A unit's copies sort after every earlier unit's, since
    // the lines of what a unit reads are new lines past all earlier ones.
    void order_strings() {
        const Vec<Pair<u32, u32>>& raw_order = plan->order;
        usize from = order_sorted.size();
        order_sorted.insert(order_sorted.end(), raw_order.begin() + isize(order_seen), raw_order.end());
        order_seen = raw_order.size();
        auto by_line = [](const Pair<u32, u32>& a, const Pair<u32, u32>& b) { return a.first < b.first; };
        std::stable_sort(order_sorted.begin() + isize(from), order_sorted.end(), by_line);
        order_sorted.erase(std::unique(order_sorted.begin() + isize(from), order_sorted.end(),
                                       [](const Pair<u32, u32>& a, const Pair<u32, u32>& b) { return a.first == b.first; }),
                           order_sorted.end());
        if (from && from < order_sorted.size() && order_sorted[from].first <= order_sorted[from - 1].first)
            stop("a unit reads lines of an earlier unit");
        struct Key {
            u32 rank, line, col, index;
        };
        Vec<Key> keys;
        const auto& copied = pp->copied_strings;
        keys.reserve(copied.size() - copied_seen);
        for (usize k = copied_seen; k < copied.size(); ++k) {
            auto [index, at] = copied[k];
            auto it = std::upper_bound(order_sorted.begin(), order_sorted.end(), at.line,
                                       [](u32 l, const Pair<u32, u32>& p) { return l < p.first; });
            if (from && usize(it - order_sorted.begin()) <= from) stop("a literal sorts into an earlier unit");
            keys.push_back({it == order_sorted.begin() ? 0 : it[-1].second, at.line, at.col, index});
        }
        copied_seen = copied.size();
        sort(keys, [](const Key& a, const Key& b) {
            return a.rank != b.rank ? a.rank < b.rank : a.line != b.line ? a.line < b.line : a.col != b.col ? a.col < b.col : a.index < b.index;
        });
        usize mapped = w2f.size(), n = lxw.strings.size() - strings_from;
        w2f.resize(n, ~0u);
        for (const Key& k : keys) {
            if (k.index - strings_from < mapped || w2f[k.index - strings_from] != ~0u) stop("a literal copied twice");
            if (next_copied == strings_from + copied_room) stop("the room for copied literals is full");
            w2f[k.index - strings_from] = next_copied++;
        }
        for (usize j = mapped; j < n; ++j) {
            u32& t = w2f[j];
            if (t == ~0u) {
                if (next_other == strings_from + copied_room + other_room) stop("the room for strings is full");
                t = next_other++;
            }
            lxf.strings[t] = lxw.strings[strings_from + j];
        }
    }

    // The preprocessor adds to the list of library headers for an #include that the driver's plan does not have
    // (Preprocessor::include_named): a computed one, and every one in a file that is read again under a second
    // spelling of its name ("../LinearMath/x.h" beside "LinearMath/x.h"), whose includes are found as it is
    // read. The parser reads the list, e.g. for what 'abs' means, and until the whole program is in it has the
    // list of the start, the headers the raw lexer found. Every reader only asks whether a header is in the
    // list, and a header is in it once for each place that names it. So a header that is named again is nothing
    // new to the parser: it gets the same answers as from the list of one thread. One that was not in the list
    // at the start it should have had from the start.
    void late_includes() {
        const Vec<String>& all = lxw.includes;
        if (all.size() == includes_seen) return;
        if (all.size() < includes_seen) stop("an include found late");
        if (named_at_start.empty()) {
            named_at_start.assign(at_start.includes.begin(), at_start.includes.end());
            std::sort(named_at_start.begin(), named_at_start.end());
        }
        for (; includes_seen < all.size(); ++includes_seen) {
            const StringView h = all[includes_seen];
            if (!std::binary_search(named_at_start.begin(), named_at_start.end(), h)) stop("an include found late");
        }
    }

    void check_facts() {
        const LexResult& a = at_start;
        if (pp->assert_off_named) stop("a bare 'assert' under NDEBUG");
        if (!lxw.line_marks.empty() || !lxf.line_marks.empty()) stop("a #line directive");
        if (lxw.weak_vars.size() != a.weak_vars.size()) stop("#pragma weak");
        if (lxf.includes.size() != a.includes.size()) stop("an include found late");
        late_includes();
        if (lxw.lazy.size() != a.lazy.size() || lxf.lazy.size() != a.lazy.size()) stop("a lazy body");
        if (lxw.lits.size() != a.lits.size() || !lxw.plugin_uses.empty() || !lxw.plugins_used.empty()
            || !lxw.collect_uses.empty() || !lxw.collect_errors.empty() || !lxw.support_given.empty())
            stop("a plugin");
        if (!lxf.pragma_targets.empty()) stop("#pragma GCC target");
        if (lxf.asm_labels.size() != a.asm_labels.size() || lxf.asm_regs.size() != a.asm_regs.size()) stop("an asm label");
        if (lxf.host_attrs.size() != a.host_attrs.size()) stop("a host attribute");
        if (lxf.sections != a.sections) stop("a section attribute");
        // (restrict_forms: the parser asks for the whole program where it would matter, Parser::rare_param.)
        if (lxf.alloc_op && !a.alloc_op && !alloc_hint) stop("an operator new or delete that the raw text does not show");
        if (lxf.plugin_attrs.size() != a.plugin_attrs.size() || lxf.plugin_attr_lists != a.plugin_attr_lists) stop("a plugin attribute");
        if (words == 1 ? pp->exc_coro_body : words == 3 && pp->exc_lib_body) stop("a macro that names exception handling");
    }

    // The attribute pass wants the next unit: preprocess it, give its strings their ids, finish its tokens.
    void pull() {
        if (pp_last) {
            feed.ended = true;
            return;
        }
        // Before the first unit: the names the stages make as they start, which the parser makes too.
        if (!begun) begun = true, give(pub_end);
        pipe_test_sleep(pipe_test().slow_helper);
        names.use_room(&room_pp, room_fin.next, names_end);
        const usize p0 = lxw.tokens.size();
        pp_last = pp->run_piped_unit();
        const usize p1 = lxw.tokens.size(), n = p1 - p0;
        check_facts();
        order_strings();
        names.use_room(&room_fin, room_strip.next, names_end);
        Vec<Token>& t = lxf.tokens;
        const usize fb = t.size();
        const usize room = t.capacity();
        if (fb + 2 * n + 64 > room) stop("the room for the tokens is full");
        t.insert(t.end(), lxw.tokens.begin() + isize(p0), lxw.tokens.begin() + isize(p1));
        for (Token *p = t.data() + fb, *e = t.data() + t.size(); p < e; ++p) {
            if (p->spelling > strings_from) p->spelling = w2f[p->spelling - 1 - strings_from] + 1;
            if (p->kind != Tok::StrLit && p->kind != Tok::PPNumber && p->kind != Tok::EmbedLit) continue;
            if (p->str >= strings_from) p->str = w2f[p->str - strings_from];
        }
        carry.files = plan, carry.shift = p0 - fb;
        finish_tokens(t, lxf, fb, true, nullptr, &carry);
        if (t.capacity() != room) stop("the tokens moved");
        if (lxf.strings.size() > usize{strings_from} + copied_room + other_room + finish_room) stop("the room for strings is full");
        check_facts();
        names.use_room(&room_strip);
        feed.last_begin = fb;
        if (pp_last) feed.ended = true;
    }
    bool pp_last = false, begun = false;

    void take_names(PipeUnit& u, const Interner::Room& r, u32& seen) {
        for (; seen < r.next; ++seen) {
            StringView n = names.name(seen);
            if (n == "co_await" || n == "co_yield" || n == "co_return") stop("a coroutine word made by pasting");
            u.names.push_back({seen, names.hash_of(seen), n});
        }
    }

    // The attribute pass has written the tokens up to `end`: a unit's, with its end mark, or the last unit's.
    void give(usize end) {
        if (lxf.tokens.size() < end || end < pub_end) stop("the tokens moved");
        PipeUnit u;
        u.tok_end = end;
        const Token* t = lxf.tokens.data();
        if (user_start + pub.size() + (end - pub_end) > limit) stop("the room for the tokens is full");
        // The library's exception words (exc_library_word), by the names there are now: no name is made here.
        u32 lib_syms[exc_unit_word_count];
        usize n_lib = 0;
        u64 lib_bits[16] = {};
        if (words != 3 && words != 1 && !exc_found) {
            usize k = 0;
            each_exc_unit_word(exc_unit_word_count, [&](StringView w) {
                if (k++ < exc_cxx_words) return;
                if (i64 id = names.find(w); id >= 0)
                    lib_syms[n_lib++] = u32(id), lib_bits[id >> 6 & 15] |= u64{1} << (id & 63);
            });
        }
        auto lib_word = [&](u32 s) {
            if (!(lib_bits[s >> 6 & 15] >> (s & 63) & 1)) return false;
            return std::find(lib_syms, lib_syms + n_lib, s) != lib_syms + n_lib;
        };
        for (usize k = pub_end; k < end; ++k) {
            if (t[k].kind != Tok::Ident) continue;
            const u32 s = t[k].sym;
            // A name this thread did not make or get: a static of the parsing thread's.
            if (s >= names_end) stop("a name of the parsing thread");
            if (words == 1) continue;
            if (pipe_contract_word(s)) {
                if (!contract_hint) stop("a contract word that the raw text does not have");
                contract_found = true;
            }
            if (s == sym_co[0] || s == sym_co[1] || s == sym_co[2]) stop("a coroutine");
            if (!exc_found && (s == S_throw || s == S_try || lib_word(s))) exc_found = true;
        }
        u.exc = exc_found;
        if (alloc_hint) {
            // A superset of what the parser's scan finds in a unit that it enters from an earlier one: there
            // it steps over every brace pair but a linkage block's, so what it finds is inside no brace that
            // this unit opened. (An unmatched closing brace only makes this count less.)
            usize braces = 0;
            for (usize k = pub_end; k + 1 < end && !u.alloc_top; ++k) {
                const Tok kind = t[k].kind;
                if (kind == Tok::LBrace) braces += !(t[k - 1].kind == Tok::StrLit && t[k - 2].kind == Tok::KwExtern);
                else if (kind == Tok::RBrace) braces -= braces != 0;
                else if (kind == Tok::Ident && !braces && t[k].sym == S_operator && t[k + 1].kind == Tok::Ident
                         && (t[k + 1].sym == S_new || t[k + 1].sym == S_delete))
                    u.alloc_top = true;
            }
            // (The word alone at the very end: the next unit's first token is not here to look at.)
            if (end > pub_end && t[end - 1].kind == Tok::Ident && t[end - 1].sym == S_operator) u.alloc_top = true;
        }
        pub.insert(pub.end(), t + pub_end, t + end);
        pub_end = end;
        take_names(u, room_pp, pp_seen), take_names(u, room_fin, fin_seen), take_names(u, room_strip, strip_seen);
        for (; copied_given < next_copied; ++copied_given) u.strings.push_back({copied_given, lxf.strings[copied_given]});
        for (; other_given < next_other; ++other_given) u.strings.push_back({other_given, lxf.strings[other_given]});
        for (; strings_seen < lxf.strings.size(); ++strings_seen)
            u.strings.push_back({u32(strings_seen), lxf.strings[strings_seen]});
        take_tail(u.attrs, lxf.attrs, attrs_seen);
        for (const LexResult::AttrRec& r : u.attrs) {
            if (r.isa || (r.fn & FnAttr::RaisesIsa)) stop("a target attribute");
            if (r.at >= end || (!pub_attrs.empty() && r.at < pub_attrs.back().at)) stop("an attribute out of its unit");
            pub_attrs.push_back(r);
        }
        take_tail(u.attr_texts, lxf.attr_texts, texts_seen);
        take_tail(u.macro_at, lxw.macro_at, macro_seen);
        if (!lxf.macro_at.empty() && lxf.macro_at.size() != at_start.macro_at.size()) stop("a macro place made late");
        u.pragmas = std::move(pragmas);
        pragmas.clear();
        take_tail(u.map, plan->map, map_seen);
        take_tail(u.line_alias, plan->line_alias, alias_seen);
        take_tail(u.line_reads, plan->line_reads, reads_seen);
        take_tail(u.order, order_sorted, order_given);
        take_tail(u.unit_lines, plan->unit_lines, lines_seen);
        take_tail(u.main_lines, *plan->main_lines, ml_seen);
        usize sets = sets_seen;
        take_tail(u.read_sets, plan->unit_read_sets, sets);
        sets = sets_seen;
        take_tail(u.exact_reads, plan->unit_exact_reads, sets);
        take_tail(u.read_after, plan->unit_read_after, sets_seen);
        {
            std::lock_guard lock(m);
            ready.push_back(std::move(u));
        }
        cv.notify_all();
    }
    i64 sym_co[3] = {-1, -1, -1};

    // What the sequential run checks or does once after all the units.
    void last_checks() {
        const Vec<Token>& t = lxf.tokens;
        if (t.size() != pub_end || t.empty() || t.back().kind != Tok::Eof) stop("the program's end");
        // Nothing the parser was given has changed since.
        if (pub.size() != t.size() - user_start
            || std::memcmp(pub.data(), t.data() + user_start, pub.size() * sizeof(Token)) != 0)
            stop("an attribute changes tokens of a unit already given");
        const usize a0 = at_start.attrs.size();
        if (lxf.attrs.size() - a0 != pub_attrs.size()
            || (!pub_attrs.empty()
                && std::memcmp(pub_attrs.data(), lxf.attrs.data() + a0, pub_attrs.size() * sizeof(LexResult::AttrRec)) != 0))
            stop("an attribute changes records of a unit already given");
        if (providers && (names.find("__import") >= 0 || names.find("__import_type") >= 0)) stop("an import of a provider");
        // The driver loads more of the library for the names that pasting made
        // (reload_library_for_pasted_names). Here that must load nothing and mark nothing.
        Vec<u32> pasted = lxw.pasted_syms;
        pasted.insert(pasted.end(), lxf.pasted_syms.begin(), lxf.pasted_syms.end());
        if (lxw.pasted_name || lxf.pasted_name) stop("a provider's pasted name");
        lxf.includes = lxw.includes;
        if (has_lib && !pasted.empty()) {
            lxf.unit_syms.swap(pasted);
            if (!library_marks_pasted(lib, lxf, t.data() + user_start, t.size() - user_start, room_fin.end))
                stop("a pasted name that the library answers");
        }
    }

    void work() {
        names.use_room(&room_pp, room_fin.next, names_end);
        lxf.tokens.assign(lxw.tokens.begin(), lxw.tokens.end());
        Preprocessor p(in, lxw.tokens, lxw);
        pp = &p;
        p.strict_directives = true;
        p.strings_own = n_strings, p.strings_from = strings_from;
        p.piped = true;
        p.start_program_files(plan);
        feed.self = this;
        feed.more = [](StripFeed& f) { static_cast<Pipeline*>(f.self)->pull(); };
        feed.unit_end = [](StripFeed& f, usize end) { static_cast<Pipeline*>(f.self)->give(end); };
        strip_feed = &feed;
        names.use_room(&room_strip);
        strip_attributes(lxf, user_start, true);
        strip_feed = nullptr;
        if (!feed.ended) stop("the program's end");
        give(lxf.tokens.size());
        last_checks();
        pp = nullptr;
    }

    static void* enter(void* self) {
        Pipeline& q = *static_cast<Pipeline*>(self);
#if defined(__linux__)
        prctl(PR_SET_NAME, "ftlc-preprocess");
        // This thread ends before the compiler does: it gives back the signal stack it takes (see the end).
        stack_t stack_before{};
        bool stack_known = sigaltstack(nullptr, &stack_before) == 0;
#endif
        alternate_signal_stack();
        pipe_role = PipeHelper;
        thread_interner = &q.names;
        pipe_use_diag_state(q.diag, q.real_map);
        lex_thread = &q.opts;
        pipe_pragmas = &q.pragmas;
        set_stack_floor(pipe_stack_bytes);
        jmp_buf out;
        pipe_helper_jmp = &out;
        if (!setjmp(out)) q.work();
        {
            std::lock_guard lock(q.m);
            q.done = true;
        }
        q.cv.notify_all();
#if defined(__linux__)
        // (A thread that ends with a signal stack it allocated itself also stops AddressSanitizer, which
        // unmaps the signal stack of a thread that ends as if it were its own.)
        if (stack_t mine{}; stack_known && sigaltstack(&stack_before, &mine) == 0 && mine.ss_sp != stack_before.ss_sp)
            std::free(mine.ss_sp);
#endif
        return nullptr;
    }

    // ---- the parsing thread

    template <class T> void append(Vec<T>& to, Vec<T>& from) {
        to.insert(to.end(), std::make_move_iterator(from.begin()), std::make_move_iterator(from.end()));
    }

    usize taken_end() const { return ends.empty() ? user_start : ends.back(); }
    char* token_at(usize i) const { return reinterpret_cast<char*>(lx->tokens.data() + i); }
    static uptr page_size() {
#if defined(__linux__)
        static const uptr size = uptr(sysconf(_SC_PAGESIZE));
        return size;
#else
        return 4096;
#endif
    }
    static char* page_down(char* p) { return reinterpret_cast<char*>(reinterpret_cast<uptr>(p) & ~(page_size() - 1)); }
    static char* page_up(char* p) { return page_down(p + page_size() - 1); }
    // Gives `v` the size `to` (within its capacity) with the new tokens reading as zero and none of them
    // written: the pages wholly inside the new part are given back to the system (the vector's memory is the
    // allocator's, private to this process and backed by no file, so the system hands out zero pages for
    // them when they are next used), and the vector's size is set. That is done to the vector's own three
    // words, and only where they are seen to be one of the two layouts known here: begin, end, end of storage
    // (libstdc++) or begin, size, capacity (a program FTLC compiles), and only if the vector then says what
    // it was told. False otherwise, with the vector as it was (the caller resizes).
    static bool room_unwritten(Vec<Token>& v, usize to) {
#if defined(__linux__)
        uptr word[3];
        const usize size = v.size(), cap = v.capacity();
        if (sizeof v != sizeof word || to > cap || to <= size || size == cap || size == 0) return false;
        std::memcpy(word, static_cast<void*>(&v), sizeof word);
        Token* const b = v.data();
        const uptr at = reinterpret_cast<uptr>(b), old = word[1];
        const bool ends = word[0] == at && word[1] == at + size * sizeof(Token) && word[2] == at + cap * sizeof(Token);
        const bool counts = word[0] == at && word[1] == size && word[2] == cap;
        if (ends == counts) return false;
        char *from = reinterpret_cast<char*>(b + size), *end = reinterpret_cast<char*>(b + to);
        char *lo = page_up(from), *hi = page_down(end);
        if (lo >= hi) {
            std::memset(from, 0, usize(end - from));
        } else {
            if (madvise(lo, usize(hi - lo), MADV_DONTNEED) != 0) return false;
            std::memset(from, 0, usize(lo - from));
            std::memset(hi, 0, usize(end - hi));
        }
        word[1] = ends ? at + to * sizeof(Token) : to;
        std::memcpy(static_cast<void*>(&v), word, sizeof word);
        if (v.data() == b && v.size() == to && v.capacity() == cap) return true;
        word[1] = old;
        std::memcpy(static_cast<void*>(&v), word, sizeof word);
        return false;
#else
        static_cast<void>(v), static_cast<void>(to);
        return false;
#endif
    }
    void guard_protect(char* from, char* to, bool open) {
#if defined(__linux__)
        if (from < to && mprotect(from, usize(to - from), open ? PROT_READ | PROT_WRITE : PROT_NONE) != 0)
            pipeline_restart("the tokens' room cannot be guarded");
#endif
    }
    // Tokens up to `to` are about to be copied in.
    void guard_open(usize to) {
        char* want = page_up(token_at(to));
        if (want + page_size() > guard_hi) pipeline_restart("the room for the tokens is full");
        if (want > guard_lo) guard_protect(guard_lo, want, true), guard_lo = want;
    }
    // Tokens up to `to` are in: close from the page that holds the end of the last one.
    void guard_close(usize to) {
        char* lo = max(guard_first, page_down(token_at(to)));
        if (lo < guard_lo) guard_protect(lo, guard_lo, false), guard_lo = lo;
        readable = min(to, usize(guard_lo - token_at(0)) / sizeof(Token));
    }
    void guard_end() {
        guard_protect(guard_lo, guard_hi, true);
#if defined(__linux__)
        // The room past the program's end is not used again: its pages go back (they read as zero, as before).
        if (char* from = page_up(token_at(taken_end())); from < guard_hi) madvise(from, usize(guard_hi - from), MADV_DONTNEED);
#endif
        guard_lo = guard_hi;
        readable = SIZE_MAX;
        guard_handlers(false);
    }
    static void guard_handlers(bool on);

    void adopt(PipeUnit& u) {
        Interner& names = global_interner;
        for (const PipeName& n : u.names)
            if (!names.adopt(n.id, n.text, n.hash)) {
                pipeline_log("name '%.*s': %s", int(n.text.size()), n.text.data(),
                             names.find(n.text) >= 0 ? "the parser has it" : "the parser looked for it");
                pipeline_restart("the parser made a name before the preprocessor");
            }
        for (auto& [id, s] : u.strings) lx->strings[id] = std::move(s);
        if (const usize from = ends.empty() ? user_start : ends.back(), n = u.tok_end - from; n) {
            const Token* src = pub_base + (from - user_start);
            if (any_scanned)
                for (usize k = 0; k < n; ++k)
                    if (u32 l = src[k].line; l / 64 < scanned.size() && (scanned[l / 64] >> (l % 64) & 1))
                        pipeline_restart("a later unit has a line the parser looked for");
            // (take() has opened the guard up to the last unit it took.)
            std::memcpy(lx->tokens.data() + from, src, n * sizeof(Token));
            ends.push_back(u.tok_end);
            unit_alloc.push_back(u.alloc_top);
            if (alloc_scanned && u.alloc_top)
                pipeline_restart("a later unit declares operator new or delete, after the parser looked for them");
        }
        lx->attrs.insert(lx->attrs.begin() + isize(attr_split), u.attrs.begin(), u.attrs.end());
        attr_split += u.attrs.size();
        // The parser keeps pointers to these texts (the messages of [[deprecated]] and [[nodiscard]]).
        if (lx->attr_texts.size() + u.attr_texts.size() > lx->attr_texts.capacity())
            pipeline_restart("the room for the attributes' texts is full");
        append(lx->attr_texts, u.attr_texts);
        append(lx->macro_at, u.macro_at);
        for (const PipePragma& p : u.pragmas) diag_pragma(p.at, p.text, p.rank);
        append(view.map, u.map);
        append(view.line_alias, u.line_alias);
        append(view.line_reads, u.line_reads);
        append(view.order, u.order);
        for (u32 first : u.unit_lines)
            if (usize k = view.unit_lines.size(); k < unit_base_files.size())
                unit_base_files[k].first = first, view.unit_lines.push_back(first);
            else pipeline_restart("a unit too many");
        append(view.main_lines, u.main_lines);
        append(view.read_sets, u.read_sets);
        append(view.exact_reads, u.exact_reads);
        append(view.read_after, u.read_after);
        exc |= u.exc;
        started = true;
    }

    // Take what the helper has given. With `wait`, sleep until it gives more or ends. True: it has ended (and
    // all it gave is taken).
    bool take(bool wait) {
        Vec<PipeUnit> got;
        bool ended;
        {
            std::unique_lock lock(m);
            if (wait && ready.empty() && !done) cv.wait(lock, [&] { return !ready.empty() || done; });
            got.swap(ready);
            ended = done;
        }
        if (got.empty()) return ended;
        // The guard is opened once for all of them and closed once behind the last (the parser reads nothing
        // in between; a unit's tokens end where it says, at or past the one before).
        guard_open(max(got.back().tok_end, taken_end()));
        for (PipeUnit& u : got) adopt(u);
        guard_close(taken_end());
        return ended;
    }

    // The helper has ended and all its units are taken: the program is whole, as lex() and strip_attributes
    // would have left it.
    void make_whole() {
        if (!joined) pthread_join(thread, nullptr), joined = true;
        if (const char* why = pipe_stopped()) pipeline_restart(why);
        if (ends.empty()) pipeline_restart("no unit");
        if (contract_hint != contract_found) pipeline_restart("the raw text has a contract word and the units have none");
        end = ends.back();
        ProgramFiles& pf = *plan;
        // The tables the parser read while they grew are now the ones the preprocessor ended with.
        auto same_map = [&] {
            if (pf.map.size() != view.map.size()) return false;
            for (usize k = 0; k < pf.map.size(); ++k)
                if (pf.map[k].first != view.map[k].first || pf.map[k].orig_line != view.map[k].orig_line
                    || pf.map[k].file != view.map[k].file)
                    return false;
            return true;
        };
        // Sequentially lex() sorts the line order here; the helper kept it sorted unit by unit.
        auto by_line = [](const Pair<u32, u32>& a, const Pair<u32, u32>& b) { return a.first < b.first; };
        stable_sort(pf.order, by_line);
        pf.order.erase(std::unique(pf.order.begin(), pf.order.end(),
                                   [](const Pair<u32, u32>& a, const Pair<u32, u32>& b) { return a.first == b.first; }),
                       pf.order.end());
        if (!same_map() || pf.line_alias != view.line_alias || pf.line_reads != view.line_reads
            || pf.order != view.order || pf.unit_lines != view.unit_lines || *pf.main_lines != view.main_lines
            || pf.unit_read_sets != view.read_sets || pf.unit_exact_reads != view.exact_reads
            || pf.unit_read_after != view.read_after)
            pipeline_restart("a table of the preprocessor changed after the parser read it");
        for (usize k = strings_from, e = usize{strings_from} + copied_room + other_room + finish_room; k < e; ++k)
            if (lx->strings[k] != (k < lxf.strings.size() ? lxf.strings[k] : String()))
                pipeline_restart("a string changed after the parser read it");
        // (LexResult::macro_at is not compared: the parser's own lexing of library bodies adds to it between
        // the units, where one thread adds after them all. Its one reader, the fix-its, sorts it.)
        if (lx->attr_texts != lxf.attr_texts)
            pipeline_restart("a table of the lexer changed after the parser read it");
        // The parser and the diagnostics go back to the driver's tables, which now hold the same.
        set_line_map(&pf.map);
        diag_set_line_alias(&pf.line_alias);
        diag_set_unit_lines(&pf.unit_lines);
        diag_set_line_order(&pf.order);
        parse_setup.line_reads = &pf.line_reads, parse_setup.unit_reads = &pf.unit_read_sets;
        parse_setup.exact_reads = &pf.unit_exact_reads, parse_setup.read_after = &pf.unit_read_after;
        parse_setup.main_lines = pf.main_lines;
        // The library, as one thread would have left it before the parser: what the parser asked of it must
        // have the same answers there.
        library_asks = nullptr;
        if (has_lib) {
            LibraryLoad& mine = *static_cast<LibraryLoad*>(lx->lib_load);
            if (!library_asks_same(lib, *lx, asks) || mine.loaded != lib.loaded || mine.nloaded != lib.nloaded)
                pipeline_restart("a pasted name changes what the library gives the parser");
            mine.need = lib.need, mine.work = lib.work, mine.gates = lib.gates;
            mine.in_place_marked = lib.in_place_marked;
            mine.strings_seen = lib.strings_seen, mine.syms_seen = lib.syms_seen;
        }
        lx->includes = lxw.includes;
        if (keep_raw) {
            lx->user_raw = in.p, lx->user_raw_n = in.size();
            if (store.empty()) lx->user_raw_owner = std::make_shared<Vec<Token>>(std::move(raw));
            else lx->user_raw_owner = std::make_shared<Vec<TokenBytes>>(std::move(store));
        }
        // (One thread scans for the operators only if the lexer saw the two words together.)
        if (alloc_found && !lxf.alloc_op) pipeline_restart("the parser found an operator new that the lexer did not");
        lx->alloc_op |= lxf.alloc_op;
        lx->may_alias |= lxf.may_alias;
        lx->restrict_forms |= lxf.restrict_forms;
        guard_end();
        whole = true;
        pipe_role = PipeNone;
        pipe_whole = nullptr;
        global_interner.note_misses(nullptr);
        pipeline_log("whole: %zu units, %zu tokens", ends.size(), end - user_start);
        if (const usize n0 = at_start.includes.size(); lx->includes.size() > n0)
            pipeline_log("includes named again: %zu, the first <%s>", lx->includes.size() - n0, lx->includes[n0].c_str());
#if defined(__linux__)
        if (const char* to = std::getenv("FTLC_PIPELINE_LOG"); to && *to) {
            struct rusage ru {};
            getrusage(RUSAGE_SELF, &ru);
            pipeline_log("memory: peak %ld kB so far; tokens: %zu the library's, %zu the units', room for %zu; the helper's: %zu, %zu and %zu",
                         ru.ru_maxrss, user_start, end - user_start, limit - user_start, lxw.tokens.size(), lxf.tokens.size(), pub.size());
            pipeline_log("rooms: strings %u of %u copied, %u of %u made, %zu of %u at the end; names %u of %u, %u of %u, %u of %u",
                         next_copied - strings_from, copied_room, next_other - strings_from - copied_room, other_room,
                         lxf.strings.size() - strings_from - copied_room - other_room, finish_room,
                         room_pp.next - names_from, room_pp.end - names_from, room_fin.next - room_pp.end,
                         room_fin.end - room_pp.end, room_strip.next - room_fin.end, room_strip.end - room_fin.end);
        }
#endif
        if (on_whole.fn) on_whole.fn(on_whole.self, end);
        // The helper's tokens have no reader left.
        Vec<Token>().swap(pub), Vec<Token>().swap(std_then), Vec<Token>().swap(lxw.tokens), Vec<Token>().swap(lxf.tokens);
        Vec<String>().swap(lxw.strings), Vec<String>().swap(lxf.strings);
        pub_base = nullptr;
        if (after_lex) after_lex(after_arg);
    }

    void finish_now() {
        while (!take(true)) {}
        make_whole();
    }
};

namespace {
Pipeline* the_pipeline = nullptr;

#if defined(__linux__)
struct sigaction guard_before[2];
// A fault in the closed part of the tokens' room, on the parsing thread: its code read past the units it has.
// Nothing is written before the whole program is in, so the compiler can start again without the pipeline.
// (SA_NODEFER: the signal is not blocked here, and so not in the compiler that execve starts.)
void guard_fault(int sig, siginfo_t* si, void*) {
    Pipeline* q = the_pipeline;
    char* at = static_cast<char*>(si->si_addr);
    if (q && pipe_role == PipeParser && at >= q->guard_lo && at < q->guard_hi)
        pipeline_restart("the parser read past the units it has");
    // Not the guard's: the handler that was there takes the fault when it happens again.
    sigaction(sig, &guard_before[sig == SIGBUS], nullptr);
}
#endif
}

void Pipeline::guard_handlers(bool on) {
#if defined(__linux__)
    if (on) {
        struct sigaction sa {};
        sa.sa_sigaction = guard_fault;
        sa.sa_flags = SA_SIGINFO | SA_ONSTACK | SA_NODEFER;
        sigemptyset(&sa.sa_mask);
        sigaction(SIGSEGV, &sa, &guard_before[0]);
        sigaction(SIGBUS, &sa, &guard_before[1]);
    } else {
        sigaction(SIGSEGV, &guard_before[0], nullptr);
        sigaction(SIGBUS, &guard_before[1], nullptr);
    }
#else
    static_cast<void>(on);
#endif
}

// How much there is to preprocess, as far as the driver's plan shows it: for each unit, the headers it
// reaches through the includes the driver has resolved. A header counts once for each unit that reaches it
// (the preprocessor looks at it again in each of them, if only to see that it may share an earlier reading);
// the library's headers are not among them. Stops counting at `enough`.
static usize pipe_header_reads(const ProgramFiles& pf, usize enough) {
    const usize files = pf.first_line.size();
    Vec<u32> seen(files, ~u32{0}), work;
    usize n = 0;
    for (u32 u = 0; u < pf.units.size() && n < enough; ++u) {
        const u32 root = pf.units[u].root;
        if (root >= files) continue;
        work.assign(1, root);
        seen[root] = u;
        while (!work.empty() && n < enough) {
            const u32 f = work.back();
            work.pop_back();
            n += f != root;
            const u32 end = f + 1 < files ? pf.first_line[f + 1] : pf.next_line;
            for (auto it = std::lower_bound(pf.includes.begin(), pf.includes.end(), pf.first_line[f],
                                            [](const Pair<u32, i32>& a, u32 l) { return a.first < l; });
                 it != pf.includes.end() && it->first < end; ++it) {
                if (it->second < 0) continue;
                u32 t = u32(it->second);
                if (t < pf.id.size() && pf.id[t] < pf.id_file.size()) t = pf.id_file[pf.id[t]];
                if (t < files && seen[t] != u) seen[t] = u, work.push_back(t);
            }
        }
    }
    return n;
}

bool pipeline_begin(
    LexResult& out, TokenSpan in, Vec<Token>& raw, Vec<TokenBytes>& store, usize n_strings, bool keep_raw
) {
    ProgramFiles* pf = lex_options.files;
    if (!pf || pf->units.size() < 2 || the_pipeline) return false;
    auto no = [](const char* why) {
        pipeline_log("not taken: %s", why);
        return false;
    };
    if (!pipeline_wanted()) return no("one job, or turned off");
    if (!pipeline_inputs_again()) return no("an input that can be read only once has been read");
    if (pipeline_memory_limited()) return no("a limit on this process's memory");
    if (!pf->share || !lex_options.cxx || lex_options.unit_langs) return no("not C++ units that share their headers");
    if (lex_options.contracts) return no("contracts");
    const PipeTest& test = pipe_test();
    if (const usize least = test.min >= 0 ? usize(test.min) : pipe_min_header_reads; pipe_header_reads(*pf, least) < least)
        return no("a small program");
    if (!pf->main_lines) return no("no table of the units' own lines");
    // The parser reads these tables through the driver's pointers; they must be this program's.
    if (parse_setup.line_reads != &pf->line_reads || parse_setup.unit_reads != &pf->unit_read_sets
        || parse_setup.exact_reads != &pf->unit_exact_reads || parse_setup.read_after != &pf->unit_read_after
        || parse_setup.main_lines != pf->main_lines || lex_options.line_map != &pf->map)
        return no("the parser's tables are not this program's");
    if (out.preprocessed) return no("the preprocessed text is asked for");
    if (!out.plugin_uses.empty() || !out.plugins_used.empty() || !out.plugin_attrs.empty() || out.plugin_attr_lists
        || !out.collect_uses.empty() || !out.collect_errors.empty() || !out.lits.empty())
        return no("a plugin");
    if (!out.line_marks.empty() || !out.pragma_targets.empty() || !out.macro_at.empty() || out.pasted_name
        || !out.pasted_syms.empty() || !out.weak_vars.empty() || !out.spliced.empty())
        return no("the lexer has left something for the preprocessor");
    if (diag_any_written()) return no("a diagnostic is out already");
    if (lex_options.plugin_trace) return no("--plugin-trace");
    if (const DebugEnv& e = debug_env(); e.image_records || e.libimage || e.demand_all || e.syms)
        return no("a debugging variable of the library");
    if (!pipeline_unwritten()) return no("this process has written something, or is a child of the command's");
    if (out.providers && (interner().find("__import") >= 0 || interner().find("__import_type") >= 0))
        return no("an import of a provider");
    // The words the parser asks the whole program for (its has_exc_, has_coro_, contract_words_): with none of
    // them in the source there is nothing to ask; with exception words the units answer as they come. A
    // coroutine word makes the parser rewrite tokens of the whole program first: not here. A contract word
    // ('pre', 'post', 'contract_assert', which are ordinary names where contracts are off) only sets
    // contract_words_: the parser is told now that one is in the raw text, and the run starts again if the
    // units turn out to have none (the word was in text that was skipped). With contracts on, the parser
    // looks at every one of them first: not here.
    // (The lexer counts the words only when it lexes in chunks: 0 is "not counted", and the parser takes it
    // as 2, "any of them may be there".)
    i64 co[3] = {interner().find("co_await"), interner().find("co_yield"), interner().find("co_return")};
    bool raw_coro = false, raw_contract = false;
    auto word = [&](u32 s) {
        raw_coro |= s == co[0] || s == co[1] || s == co[2];
        raw_contract |= pipe_contract_word(s);
    };
    if (out.exc_coro_words == 0) {
        for (const Token& t : in)
            if (t.kind == Tok::Ident) word(t.sym);
    } else if (out.exc_coro_words != 1) {
        for (u32 s : out.unit_syms) word(s);
    }
    if (raw_coro) return no("a coroutine word");
    if (raw_contract && (lex_options.contracts || lex_options.cxx26)) return no("a contract word, with contracts");
    const usize roomy = test.rooms > 0 ? usize(test.rooms) : 1;
    const usize base = out.tokens.size(), n = in.size();
    const usize limit = test.rooms ? base + roomy * (6 * n + (usize{1} << 20)) : base + n + n / 4 + 64;
    const usize token_room = 65536 + out.lazy_bytes / 2 + out.lib_demand_room;
    // Past the units' room comes the room for the tokens the parser makes (Parser::append_tokens, which fails
    // when it is full). It is never smaller than the sequential run's, which is the larger of a fixed room
    // and what its one vector of tokens has left: that vector has the capacity it has here, or twice that if
    // the preprocessor outgrew it once.
    const usize parser_room = max(token_room + template_token_room + template_token_room / 64,
                                  2 * out.tokens.capacity() - min(base, 2 * out.tokens.capacity()) + token_room);
    const usize want = limit + 1 + parser_room + 4096;
    if (want >= UINT32_MAX) return no("too many tokens");
    // The large things the pipelined run holds, asked for in one piece before anything is made: this thread's
    // room, the helper's three vectors of tokens (the preprocessor's, the finished ones, the ones it has
    // given), the helper's stack and some more. (A failed allocation later ends the compiler; here it only
    // leaves the pipeline out.)
    const usize helper_pp = base + n, helper_finished = limit + 2 * n + 4096, helper_given = limit - base;
    if (void* p = std::malloc((want + helper_pp + helper_finished + helper_given) * sizeof(Token) + pipe_stack_bytes
                              + (usize{64} << 20)))
        std::free(p);
    else return no("no memory for the tokens' room");

    // 'operator new' or 'operator delete' in the raw text: the lexer's alloc_op may come true in a later unit,
    // and the parser then scans the whole program at its first new or delete (Parser::predeclare_alloc_ops).
    // Whether one is outside every brace is a guess here (each file's own braces, the directives' lines left
    // out, whatever the conditionals keep); the units say it exactly as they come (PipeUnit::alloc_top), and
    // the guess only chooses between waiting for them all and going on with a check of each.
    // (The files are scanned on the workers, a few at a time: a file's scan starts with no brace open and at
    // a line's start, so the pieces say together what one pass over the text says.)
    std::atomic<bool> alloc_seen{false}, alloc_top_seen{false};
    {
        Vec<usize> piece{0};
        for (u32 at : pf->tok_begin)
            if (at >= piece.back() + 65536 && at < n) piece.push_back(at);
        piece.push_back(n);
        parallel_for(iota_order(piece.size() - 1), n * 3 * work_ns, [&](u32 c) {
            bool any = false, top = false;
            for (usize k = piece[c], end = piece[c + 1], braces = 0, directive = 0; k < end && k + 1 < n && !top; ++k) {
                const Token& t = in.p[k];
                if (t.line_start) directive = t.kind == Tok::Hash;
                if (t.kind == Tok::Eof) braces = 0, directive = 0;
                else if (t.kind == Tok::Ident && t.sym == S_operator && in.p[k + 1].kind == Tok::Ident
                         && (in.p[k + 1].sym == S_new || in.p[k + 1].sym == S_delete))
                    any = true, top = !braces && !directive && (k == 0 || in.p[k - 1].kind != Tok::ColonColon);
                else if (directive) continue;
                else if (t.kind == Tok::LBrace) braces += !(k >= 2 && in.p[k - 1].kind == Tok::StrLit && in.p[k - 2].kind == Tok::KwExtern);
                else if (t.kind == Tok::RBrace) braces -= braces != 0;
                if (top || (k & 4095) == 0) top |= alloc_top_seen.load(std::memory_order_relaxed);
            }
            if (any) alloc_seen.store(true, std::memory_order_relaxed);
            if (top) alloc_top_seen.store(true, std::memory_order_relaxed);
        });
    }
    const bool raw_alloc_top = alloc_top_seen.load(), raw_alloc = alloc_seen.load() || raw_alloc_top;

    if (!pipeline_can_restart()) return no("this compiler cannot start itself again here");

    Pipeline& q = *new Pipeline;
    q.lx = &out, q.plan = pf;
    q.alloc_hint = raw_alloc, q.alloc_top_hint = raw_alloc_top;
    q.user_start = base, q.limit = limit;
    q.strings_from = u32(out.strings.size()), q.n_strings = u32(n_strings);
    q.copied_room = u32(n / 4 + 16384), q.other_room = u32(n / 4 + 16384), q.finish_room = u32(n / 64 + 16384);
    if (test.rooms != 1) {
        q.copied_room = test.rooms ? u32(q.copied_room * roomy) : u32(n / 64 + 4);
        q.other_room = test.rooms ? u32(q.other_room * roomy) : u32(n / 64 + 4);
        q.finish_room = test.rooms ? u32(q.finish_room * roomy) : 2;
    }
    q.keep_raw = keep_raw;
    q.words = out.exc_coro_words;
    q.contract_hint = raw_contract;
    q.providers = out.providers != nullptr;
    for (int k = 0; k < 3; ++k) q.sym_co[k] = co[k];

    // The helper's copies: the lexer's state as the preprocessor finds it, without the tokens.
    {
        Vec<Token> prefix;
        prefix.swap(out.tokens);
        q.lxw = out;
        out.predefined_macros = nullptr;
        q.lxf = out;
        q.at_start = out;
        out.tokens.swap(prefix);
    }
    q.includes_seen = q.at_start.includes.size();
    q.lxw.tokens.reserve(helper_pp);
    q.lxw.tokens.assign(out.tokens.begin(), out.tokens.end());
    q.lxf.tokens.reserve(helper_finished);
    q.lxf.marks = {};
    q.lxf.strings.resize(usize{q.strings_from} + q.copied_room + q.other_room);
    q.next_copied = q.strings_from, q.next_other = q.strings_from + q.copied_room;
    q.copied_given = q.next_copied, q.other_given = q.next_other;
    q.strings_seen = q.lxf.strings.size();
    q.attrs_seen = q.lxf.attrs.size(), q.texts_seen = q.lxf.attr_texts.size();
    q.pub.reserve(helper_given);
    q.pub_base = q.pub.data();
    q.pub_end = base;
    q.map_seen = pf->map.size(), q.alias_seen = pf->line_alias.size(), q.reads_seen = pf->line_reads.size();
    q.lines_seen = pf->unit_lines.size(), q.ml_seen = pf->main_lines->size(), q.sets_seen = pf->unit_read_sets.size();
    if (!pf->unit_exact_reads.empty() || !pf->unit_read_after.empty() || q.sets_seen) {
        delete &q;
        return false;
    }
    q.real_map = &pf->map;
    q.raw = std::move(raw), q.store = std::move(store);
    q.in = q.store.empty() ? TokenSpan(q.raw) : TokenSpan(reinterpret_cast<const Token*>(q.store.data()), q.store.size());
    if (out.lib_load) q.lib = *static_cast<LibraryLoad*>(out.lib_load), q.has_lib = true;
    q.opts = {true, &pf->map, pf};

    // The rooms, in both interners at the same ids.
    Interner& names = global_interner;
    const u32 pp_n = test.rooms ? u32((n / 64 + 16384) * roomy) : 48, fin_n = test.rooms ? u32(8192 * roomy) : 8,
              strip_n = test.rooms ? u32(8192 * roomy) : 8;
    q.names_from = names.open_room(pp_n + fin_n + strip_n);
    q.names_end = q.names_from + pp_n + fin_n + strip_n;
    q.names = names;
    q.names.own_names_only();
    q.room_pp = {q.names_from, q.names_from + pp_n, false};
    q.room_fin = {q.room_pp.end, q.room_pp.end + fin_n, false};
    q.room_strip = {q.room_fin.end, q.names_end, false};
    q.pp_seen = q.room_pp.next, q.fin_seen = q.room_fin.next, q.strip_seen = q.room_strip.next;
    names.note_misses(&q.misses);

    q.diag = pipe_diag_state_copy();

    // The parser's side: room in its tables for what the units bring, so that taking a unit moves nothing
    // the parser may hold on to.
    out.strings.resize(usize{q.strings_from} + q.copied_room + q.other_room + q.finish_room);
    q.attr_split = out.attrs.size();
    out.attrs.reserve(out.attrs.size() + n / 16 + 65536);
    out.attr_texts.reserve(out.attr_texts.size() + n / 64 + 4096);
    out.macro_at.reserve(n / 8 + 65536);
    // From here to the whole program the driver's ProgramFiles is the helper's alone; the parser and the
    // diagnostics of this thread read the copies.
    PipeView& v = q.view;
    v.map = pf->map, v.line_alias = pf->line_alias, v.line_reads = pf->line_reads;
    v.unit_lines = pf->unit_lines, v.main_lines = *pf->main_lines;
    v.map.reserve(v.map.size() + n / 64 + 65536);
    v.line_alias.reserve(v.line_alias.size() + n / 64 + 65536);
    v.line_reads.reserve(v.line_reads.size() + n / 64 + 65536);
    v.order.reserve(n / 16 + 65536);
    v.main_lines.reserve(v.main_lines.size() * 4 + 65536);
    v.unit_lines.reserve(pf->units.size() + 1);
    v.read_sets.reserve(pf->units.size() + 1), v.exact_reads.reserve(pf->units.size() + 1);
    v.read_after.reserve(pf->units.size() + 1);
    set_line_map(&v.map);
    diag_set_line_alias(&v.line_alias);
    diag_set_unit_lines(&v.unit_lines);
    diag_set_line_order(&v.order);
    parse_setup.line_reads = &v.line_reads, parse_setup.unit_reads = &v.read_sets;
    parse_setup.exact_reads = &v.exact_reads, parse_setup.read_after = &v.read_after;
    parse_setup.main_lines = &v.main_lines;
    // Preprocessor::begin_unit lists a unit as it begins; the parser asks how many there are. A unit not in
    // yet starts past every line.
    unit_base_files.clear();
    for (const ProgramFiles::UnitFiles& u : pf->units) unit_base_files.push_back({~u32{0}, u.base});

    q.std_hint = scan_std_usings(in.begin(), 0, n, [&](u32 sym) { q.std_marks.push_back(sym); });
    sort(q.std_marks);
    q.std_marks.erase(std::unique(q.std_marks.begin(), q.std_marks.end()), q.std_marks.end());
    if (q.has_lib) library_asks = &q.asks;

    out.pipe = &q;
    the_pipeline = &q;
    pthread_attr_t attr;
    pthread_attr_init(&attr);
    pthread_attr_setstacksize(&attr, pipe_stack_bytes);
    int rc = pthread_create(&q.thread, &attr, &Pipeline::enter, &q);
    pthread_attr_destroy(&attr);
    if (rc != 0) pipeline_restart("no thread");
    // The room for the units' tokens, made while the helper reads the first unit. (The helper has tokens of
    // its own and never sees these.)
    out.tokens.reserve(want);
    // The room is several times what most programs fill (a full room starts the compiler again). Its tokens
    // are to read as zero until units are copied in; writing them all takes longer than a small program's
    // whole compile, so the vector is given its size without that where its layout allows (room_unwritten).
    const bool unwritten = Pipeline::room_unwritten(out.tokens, limit);
    prefault(out.tokens.data() + base, (unwritten ? min(n, limit - base) : limit - base) * sizeof(Token));
    if (!unwritten) out.tokens.resize(limit);
    q.guard_first = q.guard_lo = Pipeline::page_up(q.token_at(base));
    q.guard_hi = Pipeline::page_down(q.token_at(limit));
    if (q.guard_lo + Pipeline::page_size() > q.guard_hi) pipeline_restart("the room for the tokens is too small to guard");
    q.guard_lo = q.guard_hi;
    Pipeline::guard_handlers(true);
    q.guard_close(base);
#if defined(__linux__)
    // (Written all the same: what is past the size of the raw text goes back to the system until a unit
    // needs it; it reads as zero then, as now.)
    if (char* from = Pipeline::page_up(q.token_at(base + n)); !unwritten && from < q.guard_hi)
        madvise(from, usize(q.guard_hi - from), MADV_DONTNEED);
#endif
    // From here to the whole program this thread writes nothing before the helper has ended (pipe_check), and
    // neither thread uses the worker pool (run_on_workers).
    pipe_role = PipeParser;
    pipe_whole = [](const char* why) {
        pipeline_log("the parser writes: %s", why);
        the_pipeline->finish_now();
    };
    q.names_mark = names.size();
    pipeline_log("begin: %zu units, %zu raw tokens", pf->units.size(), n);
    pipeline_log("hints: operator new %d, outside braces %d; contract word %d", raw_alloc, raw_alloc_top, raw_contract);
    if (pipeline_logs()) {
        usize lit = 0, hash = 0;
        for (const Token& t : in) lit += t.kind == Tok::StrLit, hash += t.kind == Tok::Hash;
        pipeline_log("raw: %zu string literals, %zu #; %u strings before", lit, hash, q.strings_from);
    }
    // The names the helper's stages make as they start are names the parser makes when it starts: take them
    // first.
    while (!q.started && !q.whole)
        if (q.take(true)) q.make_whole();
    return true;
}

void pipeline_after_lex(LexResult& lx, void (*fn)(void*), void* arg) {
    Pipeline* q = lx.pipe;
    if (!q || q->whole) return fn(arg);
    q->after_lex = fn, q->after_arg = arg;
}

// The parser is about to start. One thread would have taken the attributes out here, after all that the driver
// does between the lexer and the parser: a name or a token made in between is numbered before the names of
// that pass, and here it came after them.
void pipeline_parse_begins(LexResult& lx) {
    Pipeline& q = *lx.pipe;
    if (global_interner.size() != q.names_mark) pipeline_restart("a name made between the lexer and the parser");
    if (lx.tokens.size() != q.limit) pipeline_restart("a token made between the lexer and the parser");
    // The page that the room shares with the library's tokens cannot be closed: before the parser reads
    // there, it must hold nothing but tokens taken.
    while (!q.whole && q.token_at(q.taken_end()) < q.guard_first)
        if (q.take(true)) q.make_whole();
}

void pipeline_on_whole(LexResult& lx, PipeWhole w) {
    Pipeline* q = lx.pipe;
    if (q->whole) return w.fn(w.self, q->end);
    q->on_whole = w;
}

bool pipeline_has_exc(LexResult& lx) {
    Pipeline& q = *lx.pipe;
    if (q.words == 1) return false;
    for (bool wait = false; !q.whole && !q.exc; wait = true)
        if (q.take(wait)) q.make_whole();
    return q.exc;
}

bool pipeline_contract_words(LexResult& lx) { return lx.pipe->contract_hint; }

usize pipeline_need(LexResult& lx, usize pos) {
    Pipeline& q = *lx.pipe;
    if (!q.whole) pipe_test_sleep(pipe_test().slow_parser);
    for (bool wait = false;; wait = true) {
        if (q.whole) return SIZE_MAX;
        if (q.take(wait)) {
            q.make_whole();
            return SIZE_MAX;
        }
        // The units that can be read to their end (the last one taken is partly behind the guard).
        usize a = q.ends.size();
        while (a && q.ends[a - 1] > q.readable) --a;
        if (a >= 2 && pos < q.ends[a - 2]) {
            if (pipe_test().scan) [[unlikely]] {
                const volatile Token* past = lx.tokens.data() + q.readable;
                if (past->kind == Tok::Eof) pipeline_log("scan: an empty room past the units");
            }
            return q.ends[a - 2];
        }
    }
}

usize pipeline_readable(LexResult& lx) { return lx.pipe->whole ? SIZE_MAX : lx.pipe->readable; }

void pipeline_alloc_found(LexResult& lx) { lx.pipe->alloc_found = true; }

usize pipeline_alloc_scan(LexResult& lx) {
    Pipeline& q = *lx.pipe;
    if (q.whole || !q.alloc_hint) return SIZE_MAX;
    usize a = q.ends.size();
    while (a && q.ends[a - 1] > q.readable) --a;
    bool later = q.alloc_top_hint || !a;
    for (usize k = a; k < q.unit_alloc.size(); ++k) later |= q.unit_alloc[k] != 0;
    if (later) {
        pipeline_log("the parser waits for the whole program: a scan for operator new and delete");
        q.finish_now();
        return SIZE_MAX;
    }
    q.alloc_scanned = true;
    return q.ends[a - 1];
}

void pipeline_finish(LexResult& lx, const char* why) {
    Pipeline& q = *lx.pipe;
    if (q.whole) return;
    pipeline_log("the parser waits for the whole program: %s", why);
    q.finish_now();
}

u8 pipeline_std_usings(LexResult& lx, Vec<u32>& marks) {
    Pipeline& q = *lx.pipe;
    if (!q.std_asked) {
        q.std_asked = true;
        // (What is behind the guard the parser has not touched: as the helper gave it.)
        const usize have = q.taken_end(), seen = min(have, q.readable);
        q.std_then.assign(lx.tokens.begin() + isize(q.user_start), lx.tokens.begin() + isize(seen));
        q.std_then.insert(q.std_then.end(), q.pub_base + (seen - q.user_start), q.pub_base + (have - q.user_start));
    }
    marks = q.std_marks;
    return q.std_hint;
}

u8 pipeline_std_usings_whole(LexResult& lx, Vec<u32>& hint, Vec<u32>& real) {
    Pipeline& q = *lx.pipe;
    if (!q.std_asked) return 0;
    // The program as it was when the parser asked: its tokens of then, and after them the ones not yet in,
    // as the helper gave them.
    std::memcpy(static_cast<void*>(q.pub.data()), q.std_then.data(), q.std_then.size() * sizeof(Token));
    const u8 state = scan_std_usings(q.pub.data() - q.user_start, q.user_start, q.end, [&](u32 sym) { real.push_back(sym); });
    sort(real);
    real.erase(std::unique(real.begin(), real.end()), real.end());
    hint = q.std_marks;
    pipeline_log("std names: hint %d/%zu, real %d/%zu", q.std_hint, hint.size(), state, real.size());
    if (state != q.std_hint) pipeline_restart("the units name std as the raw text does not");
    q.std_asked = false;
    return state;
}

void pipeline_lines_scanned(LexResult& lx, const u32* lines, usize n) {
    Pipeline& q = *lx.pipe;
    if (q.whole) return;
    for (usize k = 0; k < n; ++k) {
        u32 l = lines[k];
        if (!l || l >= diag_foreign_base) continue;
        if (l / 64 >= q.scanned.size()) q.scanned.resize(l / 64 + 1, 0);
        q.scanned[l / 64] |= u64{1} << (l % 64);
        q.any_scanned = true;
    }
    // The scan saw the tokens up to the guard; the ones taken behind it are later ones to this scan.
    const usize have = q.taken_end();
    for (usize k = min(have, q.readable); q.any_scanned && k < have; ++k)
        if (u32 l = q.pub_base[k - q.user_start].line; l / 64 < q.scanned.size() && (q.scanned[l / 64] >> (l % 64) & 1))
            pipeline_restart("a later unit has a line the parser looked for");
}

}
