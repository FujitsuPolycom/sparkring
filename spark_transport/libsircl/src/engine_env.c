/* Engine environment parsing and shared settings validation. */
#include "engine_internal.h"

static const uint64_t default_chain_mins[COLLECTIVES] = {8u << 20, 8u << 20, 4u << 20, 0};
static const uint64_t default_ring_mins[COLLECTIVES] = {4u << 20, 8u << 20, 4u << 20, DEFAULT_BCAST_RING_MIN_BYTES};

/* -- settings -------------------------------------------------------------------------------- */

SCCL_INTERNAL int env_u64(const char *name, uint64_t fallback, uint64_t lo, uint64_t hi, uint64_t *out, char *err,
                   size_t len) {
  const char *text = sccl_env(name);
  if (!text || !*text) {
    *out = fallback;
    return 0;
  }
  char *end;
  errno = 0;
  /* Digits only: strtoull would also take a sign ("-1" wraps to a huge value) and leading spaces. */
  unsigned long long value = text[0] >= '0' && text[0] <= '9' ? strtoull(text, &end, 10) : (end = (char *)text, 0);
  if (errno || *end || end == text || value < lo || value > hi) {
    put_error(err, len, "%s=%s must be an integer from %" PRIu64 " to %" PRIu64, name, text, lo, hi);
    return -1;
  }
  *out = value;
  return 0;
}

static int env_seconds_us(const char *name, double fallback, uint32_t *out, char *err, size_t len) {
  const char *text = sccl_env(name);
  double seconds = fallback;
  if (text && *text) {
    char *end;
    seconds = strtod(text, &end);
    if (*end || !(seconds >= 1e-6 && seconds <= 4294.0)) {
      put_error(err, len, "%s=%s must be between 1e-6 and 4294 seconds", name, text);
      return -1;
    }
  }
  double micros = seconds * 1e6 + 0.5;
  *out = micros >= 4294967295.0 ? 0xFFFFFFFFu : micros < 1 ? 1u : (uint32_t)micros;
  return 0;
}


/* A schedule variable: pieces (unset), chain, auto or ring. */
static int schedule_setting(const char *name, uint32_t *out, char *err, size_t len) {
  const char *text = sccl_env(name);
  if (!text || !*text || !strcmp(text, "pieces")) {
    *out = SCHEDULE_PIECES;
  } else if (!strcmp(text, "chain")) {
    *out = SCHEDULE_CHAIN;
  } else if (!strcmp(text, "auto")) {
    *out = SCHEDULE_AUTO;
  } else if (!strcmp(text, "ring")) {
    *out = SCHEDULE_RING;
  } else {
    put_error(err, len, "%s=%s: one of pieces, chain, auto, ring", name, text);
    return -1;
  }
  return 0;
}

/* A broadcast schedule variable: pieces (unset), auto or ring. */
static int bcast_schedule_setting(const char *name, uint32_t *out, char *err, size_t len) {
  const char *text = sccl_env(name);
  if (!text || !*text || !strcmp(text, "pieces")) {
    *out = SCHEDULE_PIECES;
  } else if (!strcmp(text, "auto")) {
    *out = SCHEDULE_AUTO;
  } else if (!strcmp(text, "ring")) {
    *out = SCHEDULE_RING;
  } else {
    put_error(err, len, "%s=%s: one of pieces, auto, ring", name, text);
    return -1;
  }
  return 0;
}

/* Per-collective minimums: the defaults, or the variable's value for every collective (SIRCL's rule). */
static int minimum_setting(const char *name, const uint64_t *defaults, uint64_t *out, char *err, size_t len) {
  uint64_t v;
  const char *text = sccl_env(name);
  for (int c = 0; c < COLLECTIVES; ++c) out[c] = defaults[c];
  if (!text || !*text) return 0;
  if (env_u64(name, 0, 0, UINT64_MAX >> 1, &v, err, len)) return -1;
  for (int c = 0; c < COLLECTIVES; ++c) out[c] = v;
  return 0;
}

/* Link slots a staggered ring link needs (SIRCL's protocol.ring_stagger_slots). */
static uint32_t stagger_slots(int world, uint32_t stagger) {
  return stagger ? stagger * (uint32_t)(world - 1) + 2u : 2u;
}

/* A ring stagger variable: auto (unset) gives one round when the link slots hold it, else 0. */
static int stagger_setting(const char *name, const shared_settings *s, int world, uint32_t *out, char *err,
                           size_t len) {
  const char *text = sccl_env(name);
  if (!text || !*text || !strcmp(text, "auto")) {
    *out = s->link_slots >= stagger_slots(world, 1) ? 1u : 0u;
    return 0;
  }
  uint64_t v;
  if (env_u64(name, 0, 0, MAX_RING_STAGGER, &v, err, len)) return -1;
  if (s->link_slots < stagger_slots(world, (uint32_t)v)) {
    put_error(err, len, "%s=%s needs %u link slots (SIRCL_LINK_SLOTS), the session has %u", name, text,
              stagger_slots(world, (uint32_t)v), s->link_slots);
    return -1;
  }
  *out = (uint32_t)v;
  return 0;
}

/* The link collectives' settings (SIRCL's names and defaults) and the ring plan. `pair_plan`: the pair
 * plan applies (see PAIR_RING_MIN_BYTES), which runs the ring without LIBSIRCL_RING_WINDOW (window 0,
 * cables both ways). */
static int link_settings(sccl_engine *e, shared_settings *s, int pair_plan, char *err, size_t len) {
  static const char *const piece_names[COLLECTIVES] = {"SIRCL_REDUCE_LINK_CHUNK_BYTES",
                                                       "SIRCL_GATHER_LINK_CHUNK_BYTES",
                                                       "SIRCL_SCATTER_LINK_CHUNK_BYTES",
                                                       "SIRCL_BCAST_LINK_CHUNK_BYTES"};
  uint64_t v, configured[COLLECTIVES], session_piece, wanted = 0;
  uint32_t slots_default = 2u * (uint32_t)e->world;
  if (slots_default < MIN_DEFAULT_LINK_SLOTS) slots_default = MIN_DEFAULT_LINK_SLOTS;
  if (slots_default > LINK_MAX_SLOTS) slots_default = LINK_MAX_SLOTS;
  if (env_u64("SIRCL_LINK_SLOTS", slots_default, 2, LINK_MAX_SLOTS, &v, err, len)) return -1;
  s->link_slots = (uint32_t)v;
  if (env_u64("SIRCL_LINK_CHUNK_BYTES", 0, 0, 1u << 31, &session_piece, err, len)) return -1;
  wanted = session_piece;
  for (int c = 0; c < COLLECTIVES; ++c) {
    if (env_u64(piece_names[c], 0, 0, 1u << 31, &configured[c], err, len)) return -1;
    if (configured[c] > wanted) wanted = configured[c];
  }
  /* The slot holds the largest configured piece: rounded up to 4096 bytes, at least the default and,
   * unless SIRCL_LINK_SLOT_BYTES sets it, at most 1 MiB. */
  wanted = round_up(wanted, SLOT_ALIGNMENT);
  uint64_t auto_slot = wanted > DEFAULT_LINK_SLOT_BYTES && wanted <= MAX_AUTO_LINK_SLOT_BYTES ? wanted
                                                                                              : DEFAULT_LINK_SLOT_BYTES;
  if (env_u64("SIRCL_LINK_SLOT_BYTES", auto_slot, SLOT_ALIGNMENT, 1u << 31, &v, err, len)) return -1;
  if (v % SLOT_ALIGNMENT) {
    put_error(err, len, "SIRCL_LINK_SLOT_BYTES must be a multiple of %d bytes", SLOT_ALIGNMENT);
    return -1;
  }
  s->link_slot_bytes = v;
  int session_configured = session_piece != 0;
  if (!session_piece) session_piece = DEFAULT_LINK_CHUNK_BYTES < v ? DEFAULT_LINK_CHUNK_BYTES : v;
  for (int c = 0; c < COLLECTIVES; ++c) {
    uint64_t piece = configured[c] ? configured[c] : session_piece;
    s->chunk_set[c] = configured[c] || session_configured;
    if (piece < PACK || piece % PACK || piece > s->link_slot_bytes) {
      put_error(err, len, "%s of %" PRIu64 " bytes must be a multiple of 16 up to the link slot of %" PRIu64 " bytes",
                configured[c] ? piece_names[c] : "SIRCL_LINK_CHUNK_BYTES", piece, s->link_slot_bytes);
      return -1;
    }
    s->link_chunk[c] = (uint32_t)piece;
  }
  if (env_u64("SIRCL_LINK_BLOCKS", DEFAULT_LINK_BLOCKS, 1, 64, &v, err, len)) return -1;
  s->link_blocks = (uint32_t)v;
  const char *blocks = sccl_env("SIRCL_LINK_BLOCKS");
  s->blocks_set = blocks && *blocks;
  static const char *const block_names[COLLECTIVES] = {"LIBSIRCL_REDUCE_LINK_BLOCKS", "LIBSIRCL_GATHER_LINK_BLOCKS",
                                                       "LIBSIRCL_SCATTER_LINK_BLOCKS", "LIBSIRCL_BCAST_LINK_BLOCKS"};
  static const char *const sircl_block_names[COLLECTIVES] = {"SIRCL_REDUCE_LINK_BLOCKS", "SIRCL_GATHER_LINK_BLOCKS",
                                                             "SIRCL_SCATTER_LINK_BLOCKS", "SIRCL_BCAST_LINK_BLOCKS"};
  for (int c = 0; c < COLLECTIVES; ++c) {
    /* LIBSIRCL_<collective>_LINK_BLOCKS, else SIRCL's SIRCL_<collective>_LINK_BLOCKS. */
    const char *own = sccl_env(block_names[c]);
    if (env_u64(own && *own ? block_names[c] : sircl_block_names[c], 0, 0, 64, &v, err, len)) return -1;
    s->coll_blocks[c] = (uint32_t)v;
  }
  /* A test hook: LIBSIRCL_LINK_BLOCKS_CYCLE=<n>[,<n>...] gives successive link ops these blocks per role in
   * turn (every rank issues the same ops, so every rank cycles alike), to exercise launches of one kernel
   * type with different grids. */
  e->blocks_cycle_n = 0;
  const char *cycle = sccl_env("LIBSIRCL_LINK_BLOCKS_CYCLE");
  if (cycle && *cycle) {
    char copy[160];
    snprintf(copy, sizeof copy, "%s", cycle);
    for (char *save = NULL, *item = strtok_r(copy, ",", &save); item; item = strtok_r(NULL, ",", &save)) {
      char *end;
      long n = strtol(item, &end, 10);
      if (*end || n < 1 || n > 64 || e->blocks_cycle_n == 16) {
        put_error(err, len, "LIBSIRCL_LINK_BLOCKS_CYCLE=%s: up to 16 block counts of 1 to 64", cycle);
        return -1;
      }
      e->blocks_cycle[e->blocks_cycle_n++] = (uint32_t)n;
    }
  }
  s->pair_plan = (uint32_t)pair_plan;
  if (env_u64("SIRCL_LINK_UNROLL", DEFAULT_LINK_UNROLL, 1, SCCL_CHAIN_MAX_UNROLL, &v, err, len)) return -1;
  s->link_unroll = (uint32_t)v;
  if (stagger_setting("SIRCL_RING_STAGGER", s, e->world, &s->ring_stagger, err, len) ||
      stagger_setting("SIRCL_RING_GATHER_STAGGER", s, e->world, &s->ring_gather_stagger, err, len))
    return -1;
  if (env_u64("LIBSIRCL_LINK_TILE_BYTES", DEFAULT_LINK_TILE_BYTES, PACK, 1u << 30, &v, err, len)) return -1;
  if (v % PACK || (v + s->link_chunk[COLL_SCATTER] - 1) / s->link_chunk[COLL_SCATTER] > SCCL_LINK_PIECE_COUNTERS) {
    put_error(err, len, "LIBSIRCL_LINK_TILE_BYTES must be a multiple of 16 of at most %d reduce-scatter pieces",
              SCCL_LINK_PIECE_COUNTERS);
    return -1;
  }
  s->link_tile = v;
  /* The ring that closes the chain runs when the layout's ring plan says so (SIRCL's routes.ring_window,
   * printed by tools/site_routes.py): LIBSIRCL_RING_WINDOW is this rank's ring window, the bytes each lane
   * toward the next rank of the ring keeps unacknowledged through relays (0: a cable). */
  const char *ring = sccl_env("LIBSIRCL_RING_WINDOW");
  s->ring_on = (ring && *ring) || pair_plan || (s->ring_only && e->world > 1);
  e->ring_window = 0;
  if (ring && *ring) {
    if (env_u64("LIBSIRCL_RING_WINDOW", 0, 0, 0xFFFFFFFFu, &v, err, len)) return -1;
    if (v && (v < RING_WINDOW_CHUNK || v / RING_WINDOW_CHUNK > RING_WINDOW_MAX_CHUNKS)) {
      put_error(err, len, "LIBSIRCL_RING_WINDOW=%" PRIu64 " must be 0 or hold 1 to %d chunks of %d bytes", v,
                RING_WINDOW_MAX_CHUNKS, RING_WINDOW_CHUNK);
      return -1;
    }
    e->ring_window = (uint32_t)v;
  }
  return 0;
}

/* The first setup exchange's record: the rank's position and its relayed positions. */
/* LIBSIRCL_RELAYED_LANES, "<position>=<0|1>[/<0|1>],...": 1 for every lane toward that position that crosses
 * relays, whatever its windows. tools/site_routes.py prints it on every rank of a layout with relays, so a
 * relayed lane is known as relayed even when no forward or point-to-point window is printed for it (for
 * example with --max-window 0). Fills `flags` (position by lane); -1 with `err` on a malformed value. */
SCCL_INTERNAL int relayed_lanes(uint8_t flags[MAX_POSITIONS][MAX_LANES], char *err, size_t len) {
  memset(flags, 0, sizeof(uint8_t[MAX_POSITIONS][MAX_LANES]));
  const char *text = sccl_env("LIBSIRCL_RELAYED_LANES");
  if (!text || !*text) return 0;
  if (strlen(text) >= 1024) {
    put_error(err, len, "LIBSIRCL_RELAYED_LANES is longer than 1023 characters");
    return -1;
  }
  char copy[1024];
  snprintf(copy, sizeof copy, "%s", text);
  for (char *save = NULL, *entry = strtok_r(copy, ",", &save); entry; entry = strtok_r(NULL, ",", &save)) {
    char *equals = strchr(entry, '='), *end;
    long position = equals ? strtol(entry, &end, 10) : -1;
    if (!equals || end != equals || position < 0 || position >= MAX_POSITIONS) {
      put_error(err, len, "LIBSIRCL_RELAYED_LANES entry '%s' is not <position 0-63>=<0|1>[/<0|1>]", entry);
      return -1;
    }
    int lane = 0;
    for (char *save2 = NULL, *value = strtok_r(equals + 1, "/", &save2); value;
         value = strtok_r(NULL, "/", &save2), ++lane) {
      if (lane >= MAX_LANES || (strcmp(value, "0") && strcmp(value, "1"))) {
        put_error(err, len, "LIBSIRCL_RELAYED_LANES entry for position %ld needs 1 or 2 flags of 0 or 1", position);
        return -1;
      }
      flags[position][lane] = value[0] == '1';
    }
  }
  return 0;
}

/* The positions reached through relays, as bits: those LIBSIRCL_FORWARD_WINDOWS gives a nonzero window
 * toward, and those LIBSIRCL_RELAYED_LANES marks. A malformed entry counts as none here (read_settings and
 * forward_windows() report it). */
SCCL_INTERNAL uint64_t relayed_positions(void) {
  uint8_t flags[MAX_POSITIONS][MAX_LANES];
  uint64_t mask = 0;
  if (relayed_lanes(flags, NULL, 0) == 0)
    for (int p = 0; p < MAX_POSITIONS; ++p)
      for (int l = 0; l < MAX_LANES; ++l)
        if (flags[p][l]) mask |= 1ull << p;
  const char *text = sccl_env("LIBSIRCL_FORWARD_WINDOWS");
  if (!text || !*text) return mask;
  char copy[1024];
  snprintf(copy, sizeof copy, "%s", text);
  for (char *save = NULL, *entry = strtok_r(copy, ",", &save); entry; entry = strtok_r(NULL, ",", &save)) {
    char *equals = strchr(entry, '='), *end;
    long position = strtol(entry, &end, 10);
    if (!equals || end != equals || position < 0 || position >= MAX_POSITIONS) continue;
    for (char *save2 = NULL, *value = strtok_r(equals + 1, "/", &save2); value; value = strtok_r(NULL, "/", &save2))
      if (strtoul(value, NULL, 10)) mask |= 1ull << position;
  }
  return mask;
}

/* Whether rank `peer` is reached through relays: LIBSIRCL_RELAYED_LANES marks a lane toward it, or
 * LIBSIRCL_FORWARD_WINDOWS gives a lane toward it a nonzero window. A malformed value counts as none here;
 * read_settings and forward_windows() report it. */
static int relayed_toward(const sccl_engine *e, int peer) {
  uint8_t flags[MAX_POSITIONS][MAX_LANES];
  int position = e->positions[peer];
  if (relayed_lanes(flags, NULL, 0) == 0 && position >= 0 && position < MAX_POSITIONS)
    for (int l = 0; l < MAX_LANES; ++l)
      if (flags[position][l]) return 1;
  const char *text = sccl_env("LIBSIRCL_FORWARD_WINDOWS");
  if (!text || !*text) return 0;
  char copy[1024];
  snprintf(copy, sizeof copy, "%s", text);
  for (char *save = NULL, *entry = strtok_r(copy, ",", &save); entry; entry = strtok_r(NULL, ",", &save)) {
    char *equals = strchr(entry, '='), *end;
    if (!equals || strtol(entry, &end, 10) != e->positions[peer] || end != equals) continue;
    for (char *save2 = NULL, *value = strtok_r(equals + 1, "/", &save2); value; value = strtok_r(NULL, "/", &save2))
      if (strtoul(value, NULL, 10)) return 1;
  }
  return 0;
}

/* LIBSIRCL_P2P_CHANNELS=on gives a communicator of three or more ranks SIRCL's point-to-point channels (see
 * "point-to-point channels" below), with SIRCL's channel geometry under SIRCL's names and defaults; the
 * point-to-point pack runs at most SCCL_P2P_MAX_THREADS threads per block (SIRCL's kernels up to 1024). */
static int p2p_settings(sccl_engine *e, shared_settings *s, char *err, size_t len) {
  const char *text = sccl_env("LIBSIRCL_P2P_CHANNELS");
  if (text && *text && strcmp(text, "on") && strcmp(text, "off")) {
    put_error(err, len, "LIBSIRCL_P2P_CHANNELS=%s: on or off", text);
    return -1;
  }
  s->p2p_on = text && !strcmp(text, "on") && e->world > 2;
  if (!s->p2p_on) return 0;
  uint64_t v;
  if (env_u64("SIRCL_P2P_SLOTS", P2P_DEFAULT_SLOTS, 2, 32, &v, err, len)) return -1;
  if (!is_power_of_two(v)) {
    put_error(err, len, "SIRCL_P2P_SLOTS must be a power of two from 2 to 32");
    return -1;
  }
  s->p2p_slots = (uint32_t)v;
  if (env_u64("SIRCL_P2P_SLOT_BYTES", P2P_DEFAULT_SLOT_BYTES, SLOT_ALIGNMENT, 1u << 29, &v, err, len)) return -1;
  if (v % SLOT_ALIGNMENT) {
    put_error(err, len, "SIRCL_P2P_SLOT_BYTES must be a multiple of %d bytes", SLOT_ALIGNMENT);
    return -1;
  }
  s->p2p_slot_bytes = v;
  if (env_u64("SIRCL_P2P_BLOCKS", P2P_DEFAULT_BLOCKS, 1, 64, &v, err, len)) return -1;
  s->p2p_blocks = (uint32_t)v;
  if (env_u64("SIRCL_P2P_THREADS", P2P_DEFAULT_THREADS, SCCL_P2P_MIN_THREADS, SCCL_P2P_MAX_THREADS, &v, err, len))
    return -1;
  if (v % 32) {
    put_error(err, len, "SIRCL_P2P_THREADS must be a multiple of 32 from %d to %d", SCCL_P2P_MIN_THREADS,
              SCCL_P2P_MAX_THREADS);
    return -1;
  }
  s->p2p_threads = (uint32_t)v;
  if (env_u64("SIRCL_P2P_UNROLL", P2P_DEFAULT_UNROLL, 1, SCCL_P2P_MAX_UNROLL, &v, err, len)) return -1;
  s->p2p_unroll = (uint32_t)v;
  if (env_u64("SIRCL_P2P_CHUNK_BYTES", P2P_DEFAULT_CHUNK_BYTES, PACK, 1u << 30, &v, err, len)) return -1;
  if (v % PACK) {
    put_error(err, len, "SIRCL_P2P_CHUNK_BYTES must be a multiple of 16 bytes");
    return -1;
  }
  s->p2p_chunk = (uint32_t)v;
  snprintf(s->p2p_pack, sizeof s->p2p_pack, "%s", sccl_kp_p2p_hash());
  return 0;
}

SCCL_INTERNAL int read_settings(sccl_engine *e, int emulation, char *err, size_t len) {
  shared_settings *s = &e->shared;
  uint64_t v;
  memset(s, 0, sizeof *s);
  s->magic = RECORD_MAGIC;
  s->version = RECORD_VERSION;
  s->world = (uint32_t)e->world;
  s->transport = (uint32_t)emulation;
  if (env_u64("LIBSIRCL_MAX_SIZE", DEFAULT_CAPACITY, PACK, 1u << 29, &v, err, len)) return -1;
  if (v % PACK) {
    put_error(err, len, "LIBSIRCL_MAX_SIZE must be a multiple of 16 bytes");
    return -1;
  }
  s->capacity = v;
  uint64_t piece_default = s->capacity > DEFAULT_LARGE_PIECE ? s->capacity : DEFAULT_LARGE_PIECE;
  if (env_u64("SIRCL_LARGE_PIECE_BYTES", piece_default, PACK, (1u << 30) - 1, &v, err, len)) return -1;
  if (v % PACK) {
    put_error(err, len, "SIRCL_LARGE_PIECE_BYTES must be a multiple of 16 bytes");
    return -1;
  }
  s->large_piece = v;
  s->slot_bytes = round_up(s->capacity > s->large_piece ? s->capacity : s->large_piece, SLOT_ALIGNMENT);
  if (env_u64("SIRCL_ONESHOT_MAX_BYTES", DEFAULT_ONESHOT_MAX, 0, 1u << 30, &v, err, len)) return -1;
  s->oneshot_max = v;
  if (env_u64("SIRCL_THREADS", 512, 32, 1024, &v, err, len)) return -1;
  if (v % 32) {
    put_error(err, len, "SIRCL_THREADS must be a multiple of 32 between 32 and 1024");
    return -1;
  }
  s->threads = (uint32_t)v;
  if (env_u64("SIRCL_BLOCKS", 8, 1, 1024, &v, err, len)) return -1;
  s->blocks = (uint32_t)v;
  if (env_u64("SIRCL_LARGE_BLOCKS", 32, 1, 1024, &v, err, len)) return -1;
  s->large_blocks = (uint32_t)v;
  if (!is_power_of_two(s->blocks) || !is_power_of_two(s->large_blocks)) {
    put_error(err, len, "SIRCL_BLOCKS and SIRCL_LARGE_BLOCKS must be powers of two");
    return -1;
  }
  if (env_u64("SIRCL_PACKS_PER_THREAD", 2, 1, 64, &v, err, len)) return -1;
  s->packs_per_thread = (uint32_t)v;
  if (env_u64("SIRCL_SPIN_LIMIT", DEFAULT_SPIN_LIMIT, 1, 0xFFFFFFFFu, &v, err, len)) return -1;
  s->spin_limit = (uint32_t)v;
  const char *pollers = sccl_env("SIRCL_FLAG_POLLERS");
  if (!pollers || !*pollers || !strcmp(pollers, "one-block")) {
    s->one_block = 1;
  } else if (!strcmp(pollers, "every-block")) {
    s->one_block = 0;
  } else {
    put_error(err, len, "SIRCL_FLAG_POLLERS=%s: one of one-block, every-block", pollers);
    return -1;
  }
  const char *algorithm = sccl_env("SIRCL_ALLREDUCE_ALGORITHM");
  if (!algorithm || !*algorithm || !strcmp(algorithm, "auto")) {
    e->algorithm = ALG_AUTO;
  } else if (!strcmp(algorithm, "oneshot")) {
    e->algorithm = SCCL_ALG_ONESHOT;
  } else if (!strcmp(algorithm, "twoshot")) {
    e->algorithm = SCCL_ALG_TWOSHOT;
  } else {
    put_error(err, len, "SIRCL_ALLREDUCE_ALGORITHM=%s: one of auto, oneshot, twoshot", algorithm);
    return -1;
  }
  s->algorithm_plus_one = (uint32_t)(e->algorithm + 1);
  if (env_seconds_us("SIRCL_STARTUP_WAIT_S", DEFAULT_STARTUP_WAIT_S, &s->startup_wait_us, err, len) ||
      env_seconds_us("SIRCL_SERVING_WAIT_S", DEFAULT_SERVING_WAIT_S, &s->serving_wait_us, err, len))
    return -1;
  const char *regime = sccl_env("LIBSIRCL_WAIT_REGIME");
  if (regime && *regime && strcmp(regime, "startup") && strcmp(regime, "serving")) {
    put_error(err, len, "LIBSIRCL_WAIT_REGIME=%s: startup or serving", regime);
    return -1;
  }
  int serving = regime && !strcmp(regime, "serving");
  __atomic_store_n(&e->serving, serving, __ATOMIC_RELAXED);
  s->wait_regime = (uint32_t)serving;
  const char *stop = sccl_env("LIBSIRCL_FAIL_STOP");
  if (stop && *stop && strcmp(stop, "0") && strcmp(stop, "1") && strcmp(stop, "abort")) {
    put_error(err, len, "LIBSIRCL_FAIL_STOP=%s: 0, 1 or abort", stop);
    return -1;
  }
  e->fail_stop = !stop || !*stop || !strcmp(stop, "0") ? 0 : !strcmp(stop, "1") ? FAIL_STOP_EXIT : FAIL_STOP_ABORT;
  uint8_t relayed[MAX_POSITIONS][MAX_LANES];
  if (relayed_lanes(relayed, err, len)) return -1;
  /* Read with the other settings, so that a bad value fails the first verdict on every rank. */
  if (env_u64("LIBSIRCL_LANE_CHECK_MS", 10000, 1, 600000, &v, err, len)) return -1;
  e->lane_check_ms = (int)v;
  if (traffic_class(&e->traffic_class, err, len)) return -1;
  /* The list variables are parsed from 1,024-byte copies: a longer value is refused, not cut. */
  static const char *const lists[] = {"SIRCL_PEER_ROUTES", "LIBSIRCL_FORWARD_WINDOWS", "LIBSIRCL_P2P_WINDOWS",
                                      "LIBSIRCL_RELAYED_LANES", "LIBSIRCL_CHAIN_ORDER", "SIRCL_GID_INDEX",
                                      SCCL_ENV_PROGRESS_CPU, SCCL_ENV_P2P_PROGRESS_CPU, "LIBSIRCL_LINK_BLOCKS_CYCLE"};
  for (size_t i = 0; i < sizeof lists / sizeof lists[0]; ++i) {
    const char *text = sccl_env(lists[i]);
    if (text && strlen(text) >= 1024) {
      put_error(err, len, "%s is longer than 1023 characters", lists[i]);
      return -1;
    }
  }
  const char *interval = sccl_env("LIBSIRCL_RECEIPT_INTERVAL_S");
  double seconds = 10.0;
  if (interval && *interval) {
    char *end;
    seconds = strtod(interval, &end);
    if (*end || !(seconds >= 0 && seconds <= 86400)) {
      put_error(err, len, "LIBSIRCL_RECEIPT_INTERVAL_S=%s must be a number of seconds from 0 to 86400", interval);
      return -1;
    }
  }
  e->receipt_interval_ns = (uint64_t)(seconds * 1e9);
  if (env_u64("LIBSIRCL_RING_REDUCE_PASSES", 2, 1, 2, &v, err, len)) return -1;
  const char *one_pass = sccl_env("LIBSIRCL_RING_REDUCE_ONE_PASS_RESEARCH");
  if (v == 1 && (!one_pass || strcmp(one_pass, "1"))) {
    put_error(err, len, "LIBSIRCL_RING_REDUCE_PASSES=1 (the one-pass ring relay) is research-only: one run returned "
              "differing bits on one rank and the cause is not isolated; set LIBSIRCL_RING_REDUCE_ONE_PASS_RESEARCH=1 "
              "to select it");
    return -1;
  }
  e->ring_reduce_passes = (int)v;
  s->ring_reduce_passes = (uint32_t)v;
  const char *policy = sccl_env("LIBSIRCL_CPU_POLICY");
  if (policy && *policy && strcmp(policy, "performance") && strcmp(policy, "none")) {
    put_error(err, len, "LIBSIRCL_CPU_POLICY=%s: performance or none", policy);
    return -1;
  }
  snprintf(s->kernel_pack, sizeof s->kernel_pack, "%s", sccl_kp_hash());
  snprintf(s->fold_pack, sizeof s->fold_pack, "%s", sccl_kp_fold_hash());
  snprintf(s->links_pack, sizeof s->links_pack, "%s", sccl_kp_links_hash());
  /* The chain schedule (SIRCL's settings and defaults); the pieces schedule unless chosen. */
  if (schedule_setting("SIRCL_LARGE_SCHEDULE", &s->large_schedule, err, len) ||
      schedule_setting("SIRCL_GATHER_SCHEDULE", &s->gather_schedule, err, len) ||
      schedule_setting("SIRCL_SCATTER_SCHEDULE", &s->scatter_schedule, err, len) ||
      bcast_schedule_setting("SIRCL_BCAST_SCHEDULE", &s->bcast_schedule, err, len))
    return -1;
  if (env_u64("SIRCL_CHAIN_SLOTS", DEFAULT_CHAIN_SLOTS, 2, 32, &v, err, len)) return -1;
  s->chain_slots = (uint32_t)v;
  if (env_u64("SIRCL_CHAIN_SLOT_BYTES", DEFAULT_CHAIN_SLOT_BYTES, SLOT_ALIGNMENT, 1u << 31, &v, err, len)) return -1;
  if (v % SLOT_ALIGNMENT) {
    put_error(err, len, "SIRCL_CHAIN_SLOT_BYTES must be a multiple of %d bytes", SLOT_ALIGNMENT);
    return -1;
  }
  s->chain_slot_bytes = v;
  uint64_t chunk_default = DEFAULT_CHAIN_CHUNK_BYTES < s->chain_slot_bytes ? DEFAULT_CHAIN_CHUNK_BYTES
                                                                           : s->chain_slot_bytes;
  if (env_u64("SIRCL_CHAIN_CHUNK_BYTES", chunk_default, PACK, s->chain_slot_bytes, &v, err, len)) return -1;
  if (v % PACK) {
    put_error(err, len, "SIRCL_CHAIN_CHUNK_BYTES must be a multiple of 16 bytes");
    return -1;
  }
  s->chain_chunk = (uint32_t)v;
  if (env_u64("SIRCL_CHAIN_BLOCKS", DEFAULT_CHAIN_BLOCKS, 1, 64, &v, err, len)) return -1;
  s->chain_blocks = (uint32_t)v;
  if (env_u64("SIRCL_CHAIN_UNROLL", DEFAULT_CHAIN_UNROLL, 1, SCCL_CHAIN_MAX_UNROLL, &v, err, len)) return -1;
  s->chain_unroll = (uint32_t)v;
  if (minimum_setting("SIRCL_CHAIN_MIN_BYTES", default_chain_mins, s->chain_mins, err, len) ||
      minimum_setting("SIRCL_RING_MIN_BYTES", default_ring_mins, s->ring_mins, err, len))
    return -1;
  const char *ring_only_text = sccl_env("LIBSIRCL_RING_ONLY");
  if (ring_only_text && *ring_only_text) {
    if (!strcmp(ring_only_text, "1")) {
      s->ring_only = 1;
    } else if (!strcmp(ring_only_text, "0")) {
      s->ring_only = 0;
    } else {
      put_error(err, len, "LIBSIRCL_RING_ONLY=%s: 0 or 1", ring_only_text);
      return -1;
    }
  }
  /* Pairs without SIRCL_LARGE_SCHEDULE (see PAIR_RING_MIN_BYTES): a cabled pair, or a relayed one given a
   * ring plan, runs the ring schedule from its pair minimums; a relayed pair without one runs the chain
   * from the chain minimum. On two ranks the ring and the chain add the same two values once, so their bits
   * equal the pieces'. Every variable set in the environment keeps its value; larger groups keep the
   * pieces schedule unless configured. */
  int pair_plan = 0;
  const char *large = sccl_env("SIRCL_LARGE_SCHEDULE");
  const char *ring_plan = sccl_env("LIBSIRCL_RING_WINDOW");
  int cycle_candidate = !s->ring_only && (!large || !*large) && e->world >= 3 && ring_plan && *ring_plan &&
                        s->threads >= SCCL_LINK_MIN_THREADS;
  if (!s->ring_only && (!large || !*large) && e->world == 2 && s->threads >= SCCL_LINK_MIN_THREADS) {
    const char *ring = sccl_env("LIBSIRCL_RING_WINDOW"), *ring_min = sccl_env("SIRCL_RING_MIN_BYTES");
    const char *gather = sccl_env("SIRCL_GATHER_SCHEDULE"), *scatter = sccl_env("SIRCL_SCATTER_SCHEDULE");
    const char *chain_min = sccl_env("SIRCL_CHAIN_MIN_BYTES");
    if ((ring && *ring) || !relayed_toward(e, 1 - e->rank)) {
      pair_plan = 1;
      s->large_schedule = SCHEDULE_RING;
      if (!gather || !*gather) s->gather_schedule = SCHEDULE_RING;
      if (!scatter || !*scatter) s->scatter_schedule = SCHEDULE_RING;
      if (!ring_min || !*ring_min) {
        s->ring_mins[COLL_REDUCE] = PAIR_RING_MIN_BYTES;
        s->ring_mins[COLL_GATHER] = PAIR_GATHER_RING_MIN_BYTES;
        s->ring_mins[COLL_SCATTER] = PAIR_SCATTER_RING_MIN_BYTES;
      }
      /* Below its ring minimum a reduce-scatter keeps the pieces, not the chain (SIRCL's chain minimum of
       * 4 MiB of input is below the pair's ring minimum). */
      if (!chain_min || !*chain_min) s->chain_mins[COLL_SCATTER] = PAIR_SCATTER_RING_MIN_BYTES;
    } else {
      s->large_schedule = SCHEDULE_AUTO;
    }
  }
  if (s->ring_only && e->world > 1) {
    static const char *const sched_names[COLLECTIVES] = {"SIRCL_LARGE_SCHEDULE", "SIRCL_GATHER_SCHEDULE",
                                                         "SIRCL_SCATTER_SCHEDULE", "SIRCL_BCAST_SCHEDULE"};
    for (int c = 0; c < COLLECTIVES; ++c) {
      const char *val = sccl_env(sched_names[c]);
      if (val && *val && strcmp(val, "ring")) {
        put_error(err, len, "LIBSIRCL_RING_ONLY=1 conflicts with %s=%s (unset it or set it to ring)",
                  sched_names[c], val);
        return -1;
      }
    }
    s->large_schedule = SCHEDULE_RING;
    s->gather_schedule = SCHEDULE_RING;
    s->scatter_schedule = SCHEDULE_RING;
    s->bcast_schedule = SCHEDULE_RING;
    for (int c = 0; c < COLLECTIVES; ++c) s->ring_mins[c] = 0;
  }
  int will_ring = (ring_plan && *ring_plan) || pair_plan || (s->ring_only && e->world > 1);
  int bcast_links = e->world >= 3 &&
                    (s->bcast_schedule == SCHEDULE_RING || (s->bcast_schedule == SCHEDULE_AUTO && will_ring));
  int links = s->gather_schedule != SCHEDULE_PIECES || s->scatter_schedule != SCHEDULE_PIECES ||
              s->large_schedule == SCHEDULE_RING || bcast_links;
  if ((s->large_schedule != SCHEDULE_PIECES || links) && s->threads < SCCL_LINK_MIN_THREADS) {
    put_error(err, len, "the chain and link schedules need at least %d threads per block (SIRCL_THREADS)",
              SCCL_LINK_MIN_THREADS);
    return -1;
  }
  if (link_settings(e, s, pair_plan, err, len)) return -1;
  if (s->ring_only && e->world > 1) {
    if (e->ring_window != 0) {
      put_error(err, len, "LIBSIRCL_RING_ONLY=1 requires direct cable ring neighbors "
                          "(LIBSIRCL_RING_WINDOW must be 0 or unset)");
      return -1;
    }
    if (e->relayed[e->rank]) {
      put_error(err, len, "LIBSIRCL_RING_ONLY=1 does not use relays "
                          "(unset LIBSIRCL_RELAYED_LANES and LIBSIRCL_FORWARD_WINDOWS)");
      return -1;
    }
  }
  if (p2p_settings(e, s, err, len)) return -1;
  e->link_on = e->world > 1 && links;
  if (!s->ring_on && (s->large_schedule == SCHEDULE_RING || s->gather_schedule == SCHEDULE_RING ||
                      s->scatter_schedule == SCHEDULE_RING || s->bcast_schedule == SCHEDULE_RING)) {
    put_error(err, len, "a ring schedule needs the ring plan of the layout: LIBSIRCL_RING_WINDOW on every rank "
                        "(tools/site_routes.py prints it when the ring can run)");
    return -1;
  }
  /* Chain order: LIBSIRCL_CHAIN_ORDER lists positions in chain order, the layout's (one setting per process
   * serves every communicator it joins); a communicator of some of the layout's positions (a split child, a
   * two-rank communicator) takes its members in the order the list gives them, the other positions skipped.
   * Unset, the ranks by position (the cable order of a path or cycle whose positions are ring positions). */
  int order[MAX_WORLD] = {0}, count = 0;
  const char *text = sccl_env("LIBSIRCL_CHAIN_ORDER");
  if (text && *text) {
    char copy[256];
    int listed[MAX_POSITIONS] = {0};
    snprintf(copy, sizeof copy, "%s", text);
    for (char *save = NULL, *item = strtok_r(copy, ",", &save); item; item = strtok_r(NULL, ",", &save)) {
      char *end;
      long position = strtol(item, &end, 10);
      if (*end || end == item || position < 0 || position >= MAX_POSITIONS || listed[position]) {
        put_error(err, len, "LIBSIRCL_CHAIN_ORDER=%s must list positions (0-%d) once each", text,
                  MAX_POSITIONS - 1);
        return -1;
      }
      listed[position] = 1;
      for (int r = 0; r < e->world; ++r)
        if (e->positions[r] == position) order[count++] = r;
    }
    if (count != e->world) {
      put_error(err, len, "LIBSIRCL_CHAIN_ORDER=%s names %d of %d ranks", text, count, e->world);
      return -1;
    }
  } else {
    for (int r = 0; r < e->world; ++r) order[r] = r;
    for (int i = 1; i < e->world; ++i)
      for (int k = i; k > 0 && e->positions[order[k - 1]] > e->positions[order[k]]; --k) {
        int t = order[k - 1];
        order[k - 1] = order[k];
        order[k] = t;
      }
  }
  for (int i = 0; i < 8; ++i) s->chain_order[i] = i < e->world ? order[i] : -1;
  for (int i = 0; i < e->world; ++i)
    if (order[i] == e->rank) e->chain_index = i;
  e->chain_prev = e->chain_index > 0 ? order[e->chain_index - 1] : -1;
  e->chain_next = e->chain_index < e->world - 1 ? order[e->chain_index + 1] : -1;
  e->ring_prev = s->ring_on ? order[(e->chain_index + e->world - 1) % e->world] : -1;
  e->ring_next = s->ring_on ? order[(e->chain_index + 1) % e->world] : -1;
  /* The cycle plan (see CYCLE_RING_MIN_BYTES): every rank decides it from the same exchanged data. */
  int cycle = cycle_candidate && s->ring_on;
  for (int i = 0; cycle && i < e->world; ++i) {
    int a = order[i], b = order[(i + 1) % e->world];
    if (e->relayed[a] >> e->positions[b] & 1u || e->relayed[b] >> e->positions[a] & 1u) cycle = 0;
  }
  if (cycle) {
    const char *gather = sccl_env("SIRCL_GATHER_SCHEDULE"), *scatter = sccl_env("SIRCL_SCATTER_SCHEDULE");
    const char *bcast = sccl_env("SIRCL_BCAST_SCHEDULE");
    const char *ring_min = sccl_env("SIRCL_RING_MIN_BYTES"), *chain_min = sccl_env("SIRCL_CHAIN_MIN_BYTES");
    s->cycle_plan = 1;
    s->large_schedule = SCHEDULE_RING;
    if (!gather || !*gather) s->gather_schedule = SCHEDULE_RING;
    if (!scatter || !*scatter) s->scatter_schedule = SCHEDULE_RING;
    if (!bcast || !*bcast) s->bcast_schedule = SCHEDULE_RING;
    if (!ring_min || !*ring_min) {
      s->ring_mins[COLL_REDUCE] = CYCLE_RING_MIN_BYTES;
      s->ring_mins[COLL_GATHER] = CYCLE_RING_MIN_BYTES;
      s->ring_mins[COLL_SCATTER] = CYCLE_RING_MIN_BYTES;
      s->ring_mins[COLL_BCAST] = CYCLE_BCAST_RING_MIN_BYTES;
    }
    /* Below the ring minimum the pieces stay, not the chain (whose minimums are at or below it). */
    if (!chain_min || !*chain_min)
      for (int c = 0; c < COLLECTIVES; ++c)
        if (s->chain_mins[c] < s->ring_mins[c]) s->chain_mins[c] = s->ring_mins[c];
    e->link_on = 1;
  }
  e->chain_on = e->world > 1 && !s->ring_only && s->large_schedule != SCHEDULE_PIECES;
  int classes = 0;
  uint32_t largest = s->blocks > s->large_blocks ? s->blocks : s->large_blocks;
  if (largest < 32) largest = 32;
  while ((1u << classes) <= largest) ++classes;
  e->classes = classes;
  return 0;
}

SCCL_INTERNAL const char *settings_difference(const shared_settings *a, const shared_settings *b) {
#define SAME(field, label) \
  if (a->field != b->field) return label
  SAME(magic, "record format");
  SAME(version, "record version");
  SAME(world, "world size");
  SAME(lanes, "lane count");
  SAME(transport, "transport");
  SAME(slot_bytes, "slot bytes");
  SAME(capacity, "LIBSIRCL_MAX_SIZE");
  SAME(large_piece, "SIRCL_LARGE_PIECE_BYTES");
  SAME(oneshot_max, "SIRCL_ONESHOT_MAX_BYTES");
  SAME(threads, "SIRCL_THREADS");
  SAME(packs_per_thread, "SIRCL_PACKS_PER_THREAD");
  SAME(spin_limit, "SIRCL_SPIN_LIMIT");
  SAME(algorithm_plus_one, "SIRCL_ALLREDUCE_ALGORITHM");
  SAME(startup_wait_us, "SIRCL_STARTUP_WAIT_S");
  SAME(serving_wait_us, "SIRCL_SERVING_WAIT_S");
  SAME(wait_regime, "LIBSIRCL_WAIT_REGIME");
  SAME(fail_stop, "LIBSIRCL_FAIL_STOP");
  SAME(proxy_abi, "native proxy ABI");
  SAME(graph_staging, "stream-ordered allocation (cuMemAllocAsync and the device's memory pools), which "
                      "stages unaligned buffers under CUDA graph capture");
  SAME(large_schedule, "SIRCL_LARGE_SCHEDULE");
  SAME(chain_slots, "SIRCL_CHAIN_SLOTS");
  SAME(chain_slot_bytes, "SIRCL_CHAIN_SLOT_BYTES");
  SAME(chain_chunk, "SIRCL_CHAIN_CHUNK_BYTES");
  SAME(gather_schedule, "SIRCL_GATHER_SCHEDULE");
  SAME(scatter_schedule, "SIRCL_SCATTER_SCHEDULE");
  SAME(bcast_schedule, "SIRCL_BCAST_SCHEDULE");
  SAME(link_slots, "SIRCL_LINK_SLOTS");
  SAME(link_slot_bytes, "SIRCL_LINK_SLOT_BYTES");
  SAME(ring_on, "the ring plan (LIBSIRCL_RING_WINDOW)");
  SAME(ring_stagger, "SIRCL_RING_STAGGER");
  SAME(ring_gather_stagger, "SIRCL_RING_GATHER_STAGGER");
  SAME(link_tile, "LIBSIRCL_LINK_TILE_BYTES");
  SAME(link_blocks, "SIRCL_LINK_BLOCKS");
  SAME(blocks_set, "SIRCL_LINK_BLOCKS");
  SAME(pair_plan, "the pair plan (SIRCL_LARGE_SCHEDULE, LIBSIRCL_FORWARD_WINDOWS, LIBSIRCL_RING_WINDOW)");
  SAME(cycle_plan, "the cycle plan (SIRCL_LARGE_SCHEDULE, LIBSIRCL_FORWARD_WINDOWS, LIBSIRCL_RING_WINDOW)");
  SAME(ring_reduce_passes, "LIBSIRCL_RING_REDUCE_PASSES");
  SAME(ring_only, "LIBSIRCL_RING_ONLY");
  SAME(p2p_on, "LIBSIRCL_P2P_CHANNELS");
  SAME(p2p_abi, "point-to-point native ABI");
  SAME(p2p_slots, "SIRCL_P2P_SLOTS");
  SAME(p2p_slot_bytes, "SIRCL_P2P_SLOT_BYTES");
  SAME(p2p_blocks, "SIRCL_P2P_BLOCKS");
  SAME(p2p_threads, "SIRCL_P2P_THREADS");
  SAME(p2p_unroll, "SIRCL_P2P_UNROLL");
  SAME(p2p_chunk, "SIRCL_P2P_CHUNK_BYTES");
#undef SAME
  if (memcmp(a->coll_blocks, b->coll_blocks, sizeof a->coll_blocks)) return "LIBSIRCL_*_LINK_BLOCKS";
  if (memcmp(a->chunk_set, b->chunk_set, sizeof a->chunk_set)) return "link pieces (SIRCL_*LINK_CHUNK_BYTES)";
  if (memcmp(a->chain_mins, b->chain_mins, sizeof a->chain_mins)) return "SIRCL_CHAIN_MIN_BYTES";
  if (memcmp(a->ring_mins, b->ring_mins, sizeof a->ring_mins)) return "SIRCL_RING_MIN_BYTES";
  if (memcmp(a->link_chunk, b->link_chunk, sizeof a->link_chunk)) return "link pieces (SIRCL_*LINK_CHUNK_BYTES)";
  if (strcmp(a->kernel_pack, b->kernel_pack)) return "transport kernel pack";
  if (strcmp(a->fold_pack, b->fold_pack)) return "fold kernel pack";
  if (strcmp(a->links_pack, b->links_pack)) return "link kernel pack";
  if (strcmp(a->p2p_pack, b->p2p_pack)) return "point-to-point kernel pack";
  if (memcmp(a->chain_order, b->chain_order, sizeof a->chain_order)) return "chain order (LIBSIRCL_CHAIN_ORDER)";
  return NULL;
}

