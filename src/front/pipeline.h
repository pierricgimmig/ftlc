// MIT License, see LICENSE
// Copyright (c) 2026 Rysana, Inc.

#pragma once

#include "front/lexer.h"

// The pipelined front end: see support/pipeline.h for the rule it keeps and front/pipeline.cpp for the work.
//
// lex() starts it in place of its own preprocessing when the program allows (pipeline_begin). From then on
// LexResult::pipe is set and the user's tokens come unit by unit: the parser asks for the units it needs
// (pipeline_need) and is told when the whole program is in.

namespace Ftl {

// What a program says of the names of std, in the tokens [from, end) of `at`. 1: it opens all of std, or names
// std in a way this does not follow. 2: `mark` was called for the names it declares in std or takes out of it.
template <class Mark> u8 scan_std_usings(const Token* at, usize from, usize end, Mark mark) {
    for (usize k = from; k < end; ++k) {
        while (k < end && at[k].kind != Tok::KwNamespace && at[k].kind != Tok::KwUsing) ++k;
        if (k >= end) break;
        if (at[k].kind == Tok::KwNamespace) {
            usize n = k + 1 < end && at[k + 1].kind == Tok::ColonColon ? k + 2 : k + 1;
            if (n >= end || at[n].kind != Tok::Ident || at[n].sym != S_std) continue;
            if (n + 1 >= end || at[n + 1].kind != Tok::LBrace) return 1;
            for (usize i = n + 2, depth = 1; i < end && depth; ++i) {
                if (opens(at[i].kind)) ++depth;
                else if (closes(at[i].kind)) --depth;
                else if (depth == 1 && at[i].kind == Tok::Ident) mark(at[i].sym);
            }
            continue;
        }
        bool from_std = false, alias = false;
        u32 last = 0;
        for (usize i = k + 1, depth = 0; i < end; ++i) {
            Tok t = at[i].kind;
            if (opens(t)) ++depth;
            if (closes(t) && depth) --depth;
            if (depth) continue;
            if (t == Tok::Ident) {
                if (at[i].sym == S_std && i + 1 < end && at[i + 1].kind == Tok::ColonColon) from_std = true;
                last = at[i].sym;
            } else if (t == Tok::Assign || t == Tok::KwNamespace) {
                alias = true;
            } else if (t == Tok::Comma || t == Tok::Semi || t == Tok::LBrace || t == Tok::RBrace) {
                if (from_std && !alias && last) mark(last);
                from_std = alias = false;
                last = 0;
                if (t != Tok::Comma) break;
            }
        }
    }
    return 2;
}

struct Pipeline;
struct TokenBytes;

// What the parser must hear when the whole program is in: where the user's tokens end.
struct PipeWhole {
    void (*fn)(void* self, usize end) = nullptr;
    void* self = nullptr;
};

// lex(): preprocess `in` (the program's raw tokens, which `raw` or `store` owns) on a helper thread. False:
// this program is not one the pipeline takes, nothing was done.
bool pipeline_begin(
    LexResult& out, TokenSpan in, Vec<Token>& raw, Vec<TokenBytes>& store, usize n_strings, bool keep_raw
);
// How lex() reaches pipeline_begin. The compiler's driver sets it; a tool that has the lexer and no parser
// (tools/mkimage.cpp) leaves it null and lexes as before.
extern bool (*pipeline_start)(
    LexResult& out, TokenSpan in, Vec<Token>& raw, Vec<TokenBytes>& store, usize n_strings, bool keep_raw
);
// The driver's work that follows lex() and reads what the preprocessor left: run once the whole program is in.
void pipeline_after_lex(LexResult& lx, void (*fn)(void*), void* arg);
// The parser's own tokens go past the room kept for the user's (LexResult::tokens has that size from the
// start); `w` is called once the whole program is in, at once if it already is.
void pipeline_on_whole(LexResult& lx, PipeWhole w);
// The parser is about to start: nothing may have been named or added to the tokens since pipeline_begin.
void pipeline_parse_begins(LexResult& lx);
// Does the program throw or catch (the parser's has_exc_)? Waits until a unit says yes or all have said no.
bool pipeline_has_exc(LexResult& lx);
// The first token of the user's that the parser cannot read yet (SIZE_MAX once the program is whole): the
// tokens' room is closed from there (Pipeline::guard_lo), and a read past it starts the compiler again.
usize pipeline_readable(LexResult& lx);
// Parser::predeclare_alloc_ops scans from where the parser is to the end of the program for declarations of
// 'operator new' and 'operator delete' outside every brace, if the lexer saw those two words together anywhere
// (LexResult::alloc_op, which the last unit may still set). Before the whole program is in: SIZE_MAX if the
// raw text has no such pair (the flag is false, and the run stops if a unit makes one) or if the whole program
// is in now (the raw text looked to have one outside every brace, or a unit behind the guard has one: this
// waited); else the end of the last unit that the parser can read, to scan up to, as if the flag were set.
// Every unit after that one is checked as it comes, and the run starts again if one has such a declaration.
usize pipeline_alloc_scan(LexResult& lx);
// That scan, cut short, found one.
void pipeline_alloc_found(LexResult& lx);
// The parser needs the whole program here: wait for the helper and take everything.
void pipeline_finish(LexResult& lx, const char* why);
// Has the program a contract word (the parser's contract_words_)? The raw text's answer; the pipelined run
// starts again if the units' answer is another.
bool pipeline_contract_words(LexResult& lx);
// The parser is at token `pos`. Returns when it may parse on from there: the unit `pos` is in and the unit
// after it are in, or the whole program is. The result is the first position it must ask again at (SIZE_MAX
// once the program is whole).
usize pipeline_need(LexResult& lx, usize pos);
// The names of std that the parser must not take for a missing 'std::' (Parser::check_std_prefix), which it
// finds with a scan of the whole program at the first name it checks. Before the whole program is in, the
// answer is the one that the same scan of the raw tokens gave, and the parser's tokens as they are now are
// kept: pipeline_std_usings_whole scans the program as it was at that moment. 0 from it: nothing was asked.
u8 pipeline_std_usings(LexResult& lx, Vec<u32>& marks);
u8 pipeline_std_usings_whole(LexResult& lx, Vec<u32>& hint, Vec<u32>& real);
// A scan of the tokens from the parser's unit to the end found these lines (Parser::read_reached): the units
// that come in later must not have them.
void pipeline_lines_scanned(LexResult& lx, const u32* lines, usize n);

}
