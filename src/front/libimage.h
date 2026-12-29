// MIT License, see LICENSE
// Copyright (c) 2026 Rysana, Inc.

#pragma once

#include "front/lexer.h"

namespace Ftl {

String build_library_image();
struct LibraryLoad {
    struct Seg {
        const u8* filter = nullptr;
        const u8* filter_end = nullptr;
        u32 str_base = 0, lazy_base = 0, nstr = 0, nlazy = 0;
        u32 body = 0;
        u8 kind = 0;
        bool c_shared = false;
    };
    Vec<Seg> segs;
    struct Gate {
        u32 nword = 0, nkey = 0;
        const u8* words = nullptr;
        const u8* keys = nullptr;
        bool open = false;
    };
    struct Part {
        usize first = 0;
        u32 word = 0;
        i32 dup = -1;
        const u8* chunks = nullptr;
        const u8* hooks = nullptr;
        const u8* ent = nullptr;
        const u8* pay = nullptr;
        const u8* always = nullptr;
        u32 nrec = 0, nhook = 0, npay = 0, nalways = 0;
    };
    Vec<u8> need;
    Vec<u32> demand;
    usize demand_room = 0;
    Vec<u32> in_place;
    Vec<u32> in_place_marked;
    Vec<u32> work;
    Vec<u32> conds;
    Vec<u64> loaded;
    Vec<i32> body_part;
    Vec<Gate> gates;
    Vec<Part> parts;
    const u8* post_at = nullptr;
    const u8* posts = nullptr;
    usize nloaded = 0, user_start = 0, strings_seen = 0;
    u32 syms_seen = 0;
    u32 nsym = 0;
    u32 nbody = 0;
    bool trusted = false;
};
bool load_library_image(
    const void* data, usize size, bool cxx, bool strict, const Vec<StringView>& headers, bool all_sections,
    LexResult& lx, LibraryLoad& load, bool trusted = false
);
bool library_image_may_name(const void* data, usize size, StringView name);
bool library_image_current(const void* data, usize size);
void place_library_tokens(void* load, const Token* unit, usize n, LexResult& lx);
usize demand_library(void* load, u32 sym, LexResult& lx, Vec<Pair<usize, u32>>& recs);
// The pipelined front end (front/pipeline.cpp). Before the whole program is in, the parser asks the library
// without the marks that the names pasted in later units leave (reload_library_for_pasted_names). What it
// asks and gets is noted here; when the program is whole the same is asked of the library as one thread would
// have left it, and the answers must be the same.
struct LibraryAsk {
    u32 sym = 0;
    bool keys = false;
    Vec<u32> got;
};
extern Vec<LibraryAsk>* library_asks;
bool library_asks_same(LibraryLoad& f, LexResult& lx, const Vec<LibraryAsk>& asks);
// reload_library_for_pasted_names's marking, with the names it reads ending at `syms_end`. False: it would
// load more of the library.
bool library_marks_pasted(LibraryLoad& f, LexResult& lx, const Token* user, usize n, u32 syms_end);
bool library_left_out(const void* load, u32 sym);
void library_demand_keys(void* load, Vec<u32>& out);
usize library_mark_demand_keys(void* load, Vec<u8>& pend, usize size);
usize reload_library_for_pasted_names(LibraryLoad& load, LexResult& lx);
struct PluginSupportText {
    const char* name;
    const char* text;
    const PluginSupportText* next;
    static inline const PluginSupportText* first = nullptr;
    PluginSupportText(const char* n, const char* t) noexcept : name(n), text(t), next(first) { first = this; }
};
bool image_plugin_support(StringView name, StringView text, Vec<Token>& toks, Vec<String>& strs);
Vec<Pair<StringView, StringView>> prelude_sections();
bool prelude_section_wanted(StringView names, const Vec<StringView>& headers, bool all);

}
