# heap

Bob's allocator: `#[global_allocator]` in `src/main.rt`. It is the heap of [Rattle](https://github.com/anthropics/rattle)'s library with the parts left out that Bob's threads do not need, and its proofs with them, so it takes less of the program and keeps less memory. `bazel build //heap:pool` proves it alone.

Read `src/` from `lib.rt` through `alloc.rt`, `local.rt`, `recent.rt`, `abandoned.rt`, `segment.rt`, `page.rt` and `vacant.rt`, and then `specs/`. The README of the library's heap explains the ideas that both have: a heap for each thread, frees from any thread, segments of 2 MiB, huge pages, the right to free a block as something that only `allocate` makes.

## What is different here

- **No heap borrows pages of threads that have ended.** What such a thread leaves waits until its blocks are freed, and its segments then go to the list of empty ones. The library lends their free pages to other heaps, which takes marks for what each has room for. Bob's threads are few and end together with the picture.
- **Frees in a segment that no heap has go one by one,** not in runs of up to 64 neighbors.
- **Four empty segments stay mapped, not up to 64.** Pictures of a film need the same ones again, and more only raised the peak.
- **A growing large block gets what was asked for.** The library may hand it a kept mapping of up to 16 MiB with room to grow. For a few lists at a time that was most of the memory of a small film.
- **A zeroed block of 8 KiB to 256 KiB is cleared by writing,** not cut from pages that are known to be still zeros.
- **Taking or freeing a block is a call with only its size (and the block),** where the alignment is at most 16, as nearly all are. It is known at each such place, which then needs no code to pass it on.
- Slow paths are kept out of line (`#[inline(never)]`).

## Limits

- When the host refuses a new segment, a heap trims and tries once more. Then it gives null. A refused large block trims too, and gives back what is kept. It never aborts for lack of memory.
- A thread's stack is asked for by the library, which knows only its own heap. `render::crew` has this one give back its kept blocks when little is left.
- Above 8 KiB, room in what ended threads left goes unused until the page is empty.
- No proof bounds memory or time, and none rules out a leak.
- `proofs/Calling` restates each contract, so update it with the source.

## Licenses

The files are Rattle's (Apache-2.0, [LICENSE-APACHE](LICENSE-APACHE)), changed for Bob. The design and some files, which say so, are after [mimalloc](https://github.com/microsoft/mimalloc) (MIT, [LICENSE-MIT](LICENSE-MIT)).
