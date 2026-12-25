// What passes between the host and a lane: the search it is to make and what came of it. Same layout everywhere.
#pragma once
// who: which player searches, and above bit 0 its net (matches only). spent: nodes of the limit used up before the start.
// count: searches of this player in the game, with this one.
struct Job { rg::BPos root; u64 keys[RG_GAME]; int nkeys, lane, count, who = 0; u32 spent = 0; };
struct Done { rg::Result r; int lane; u32 overflow; int max_fp, max_arena; };
