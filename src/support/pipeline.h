// MIT License, see LICENSE
// Copyright (c) 2026 Rysana, Inc.

#pragma once

#include <setjmp.h>

// The pipelined front end (front/pipeline.cpp): a helper thread preprocesses the units, finishes their tokens
// and takes their attributes out while the main thread parses the units that are ready.
//
// The run must give what the sequential run gives. Whatever cannot be shown to do so stops the pipelined run:
// nothing has been written yet (no diagnostic, no file), so the compiler starts itself again with the pipeline
// off. A diagnostic of either thread is one such event: the sequential run prints the preprocessor's
// diagnostics before the parser's, and builds them from tables of the whole program.

namespace Ftl {

enum : int { PipeNone = 0, PipeHelper = 1, PipeParser = 2 };
extern thread_local int pipe_role;
extern thread_local jmp_buf* pipe_helper_jmp;

// This thread is about to do what the pipelined run cannot stand behind. On the helper thread: note why and
// leave the helper's work. On the parsing thread: start the compiler again.
[[noreturn]] void pipe_stop(const char* why);
// This thread is about to write something (a diagnostic, the end of the run). The helper thread stops. The
// parsing thread first brings the whole program in (pipe_whole: it waits for the helper, takes all that is
// left and checks it, or starts the compiler again), so that what it writes is what the sequential run writes.
void pipe_checked(const char* why);
inline void pipe_check(const char* why) {
    if (pipe_role) [[unlikely]] pipe_checked(why);
}
extern void (*pipe_whole)(const char* why);
// Why the helper stopped, or null.
const char* pipe_stopped();
[[noreturn]] void pipeline_restart(const char* why);
void pipeline_remember_args(char** argv);
// The pipeline may run: more than one job, not turned off (FTLC_PIPELINE=0), and the arguments are known.
bool pipeline_wanted();
// Starting again is the pipelined run's way out, so it must be known to work before the run begins: the link
// to the running program must be this program (under an emulator such as valgrind it is the emulator, and the
// run is not taken; FTLC_PIPELINE_SELF names the program there, for tests, and the count of write calls,
// which then has the emulator's own, is not used), and the system must let the program be started from
// itself (a child is started and leaves at once: pipeline_probe). Asked once, when a program is about to be
// pipelined.
bool pipeline_can_restart();
// First thing in main(): leave at once if this process is that child.
void pipeline_probe();
bool pipeline_unwritten();
// Starting again reads every input a second time, which gives the same bytes for a regular file that the
// compiler opens by its name, and not for a pipe, a FIFO, a terminal or the standard input (the first start
// has taken the bytes). So every read of an input says what it reads, before it takes a byte:
//   - pipeline_before_open, before an input is opened by name. While the pipeline runs (on its two threads)
//     the run stops here if the name is not a regular file's, with the input untouched (not even opened: a
//     FIFO that is opened and closed loses what its writer wrote).
//   - pipeline_input, when the kind of an open input is known: `again` says that it reads the same a second
//     time. One that does not is remembered, and the pipeline is not taken after it (pipeline_inputs_again).
void pipeline_before_open(const char* path);
void pipeline_input(bool again);
bool pipeline_inputs_again();
// A limit on this process's address space or data (ulimit -v, -d): the pipelined run holds more memory at a
// time than the sequential run, and running out of memory ends the compiler where it stands; it cannot start
// again from there. Under such a limit the pipeline is not taken.
bool pipeline_memory_limited();
// One line to the file FTLC_PIPELINE_LOG names, if it is set (for tests).
void pipeline_log(const char* fmt, ...);
bool pipeline_logs();

}
