/* Engine topology, progress thread placement, forward windows, route tables, and GID indices. */
#include "engine_internal.h"

/* -- progress thread placement ------------------------------------------------------------------- */

/* The CPUs of the fastest class among `allowed` into `fast`: by the Arm part number of each CPU in
 * /proc/cpuinfo (Cortex-X925 0xd85 above Cortex-A725 0xd87 on a GB10), else by sysfs cpu_capacity within
 * 15% of the largest. Returns the count, or 0 when no source distinguishes classes. */
static int fastest_cpus(const cpu_set_t *allowed, cpu_set_t *fast) {
  static const struct { unsigned part; int tier; } tiers[] = {
      {0xd44, 3}, {0xd48, 3}, {0xd4e, 3}, {0xd82, 3}, {0xd85, 3},  /* Cortex-X1, X2, X3, X4, X925 */
      {0xd47, 2}, {0xd4d, 2}, {0xd81, 2}, {0xd87, 2},              /* Cortex-A710, A715, A720, A725 */
      {0xd46, 1}, {0xd80, 1}};                                     /* Cortex-A510, A520 */
  enum { CPUS = 1024 };
  int rank_of[CPUS];
  int cpu = -1, top = 0, low = 1 << 30, known = 0, count = 0;
  for (int c = 0; c < CPUS; ++c) rank_of[c] = 0;
  FILE *f = fopen("/proc/cpuinfo", "r");
  char line[256];
  while (f && fgets(line, sizeof line, f)) {
    unsigned part;
    if (sscanf(line, "processor : %d", &cpu) == 1 || sscanf(line, "processor\t: %d", &cpu) == 1) continue;
    char *colon = strchr(line, ':');
    if (!colon || strncmp(line, "CPU part", 8) || cpu < 0 || cpu >= CPUS || sscanf(colon + 1, "%x", &part) != 1)
      continue;
    rank_of[cpu] = 2;
    for (size_t t = 0; t < sizeof tiers / sizeof tiers[0]; ++t)
      if (tiers[t].part == part) rank_of[cpu] = tiers[t].tier;
  }
  if (f) fclose(f);
  for (int c = 0; c < CPUS; ++c)
    if (CPU_ISSET(c, allowed) && rank_of[c]) ++known;
  if (known != CPU_COUNT(allowed)) {
    /* No part numbers for every CPU: sysfs capacities. */
    known = 0;
    for (int c = 0; c < CPUS; ++c) {
      rank_of[c] = 0;
      if (!CPU_ISSET(c, allowed)) continue;
      char path[96];
      snprintf(path, sizeof path, "/sys/devices/system/cpu/cpu%d/cpu_capacity", c);
      FILE *g = fopen(path, "r");
      if (g && fscanf(g, "%d", &rank_of[c]) == 1 && rank_of[c] > 0) ++known;
      if (g) fclose(g);
    }
    if (known != CPU_COUNT(allowed)) return 0;
    int largest = 0;
    for (int c = 0; c < CPUS; ++c)
      if (rank_of[c] > largest) largest = rank_of[c];
    for (int c = 0; c < CPUS; ++c) rank_of[c] = rank_of[c] && rank_of[c] * 100 >= largest * 85 ? 2 : rank_of[c] ? 1 : 0;
  }
  for (int c = 0; c < CPUS; ++c)
    if (CPU_ISSET(c, allowed) && rank_of[c]) {
      if (rank_of[c] > top) top = rank_of[c];
      if (rank_of[c] < low) low = rank_of[c];
    }
  if (top == low) return 0;
  CPU_ZERO(fast);
  for (int c = 0; c < CPUS; ++c)
    if (CPU_ISSET(c, allowed) && rank_of[c] == top) {
      CPU_SET(c, fast);
      ++count;
    }
  return count;
}

static void format_cpus(const cpu_set_t *set, char *out, size_t len) {
  size_t used = 0;
  out[0] = 0;
  for (int c = 0; c < CPU_SETSIZE && used < len; ++c) {
    if (!CPU_ISSET(c, set) || (c > 0 && CPU_ISSET(c - 1, set))) continue;
    int last = c;
    while (last + 1 < CPU_SETSIZE && CPU_ISSET(last + 1, set)) ++last;
    used += (size_t)snprintf(out + used, len - used, last > c ? "%s%d-%d" : "%s%d", used ? "," : "", c, last);
  }
}

/* Start the transport's progress thread and, with point-to-point channels, the channels' progress thread.
 * SIRCL_PROGRESS_CPU (SIRCL_P2P_PROGRESS_CPU for the channels' thread), when set, pins it (the native layer
 * reads it). Otherwise LIBSIRCL_CPU_POLICY=performance (the default) keeps the threads on the fastest CPU
 * class this thread may use, so they never run on an efficiency core, where every op of the group waits for
 * them; `none` leaves them to the scheduler. A thread inherits its creator's affinity, so the starts run
 * under that set and this thread's own affinity is restored afterwards. Returns 0, 1 when the transport's
 * thread failed to start and 2 when the channels' thread did. */
SCCL_INTERNAL int start_progress(sccl_engine *e) {
  const char *pinned = sccl_env(SCCL_ENV_PROGRESS_CPU);
  const char *policy = sccl_env("LIBSIRCL_CPU_POLICY");
  snprintf(e->progress_cpus, sizeof e->progress_cpus, "%s", pinned && *pinned ? pinned : "unpinned");
  cpu_set_t mine, fast;
  int placed = !(pinned && *pinned) && !(policy && !strcmp(policy, "none")) &&
               pthread_getaffinity_np(pthread_self(), sizeof mine, &mine) == 0 && fastest_cpus(&mine, &fast) > 0 &&
               pthread_setaffinity_np(pthread_self(), sizeof fast, &fast) == 0;
  if (placed) format_cpus(&fast, e->progress_cpus, sizeof e->progress_cpus);
  int rc = e->transport->start(e->proxy) ? 1 : 0;
  if (!rc && e->p2p && e->p2p_transport->start(e->p2p)) rc = 2;
  if (placed) pthread_setaffinity_np(pthread_self(), sizeof mine, &mine);
  return rc;
}

/* -- forward windows of relayed lanes ------------------------------------------------------------ */

/* LIBSIRCL_FORWARD_WINDOWS: <position>=<bytes>[/<bytes>],... the forward window of each lane toward the
 * rank at that position (SIRCL's routes.forward_windows for the layout; tools/site_routes.py prints it),
 * 0 for a direct lane; positions outside the communicator are ignored. SIRCL_FORWARD_CHUNK_BYTES is the
 * chunk a windowed stripe is posted in (SIRCL's default 32,768). */
/* The native proxy accepts a forward window of 1 to 60 chunks (roce_set_forward). */
enum { FORWARD_MAX_CHUNKS = 60 };
SCCL_INTERNAL int forward_windows(sccl_engine *e, char *err, size_t len) {
  memset(e->forward, 0, sizeof e->forward);
  e->forward_lanes = 0;
  uint64_t chunk;
  if (env_u64("SIRCL_FORWARD_CHUNK_BYTES", 32768, PACK, 1u << 30, &chunk, err, len)) return -1;
  if (chunk % PACK) {
    put_error(err, len, "SIRCL_FORWARD_CHUNK_BYTES must be a multiple of 16 bytes");
    return -1;
  }
  e->forward_chunk = (uint32_t)chunk;
  const char *text = sccl_env("LIBSIRCL_FORWARD_WINDOWS");
  if (!text || !*text) return 0;
  char copy[1024];
  snprintf(copy, sizeof copy, "%s", text);
  for (char *save = NULL, *entry = strtok_r(copy, ",", &save); entry; entry = strtok_r(NULL, ",", &save)) {
    char *equals = strchr(entry, '=');
    char *end;
    long position = equals ? strtol(entry, &end, 10) : -1;
    if (!equals || end != equals || position < 0) {
      put_error(err, len, "LIBSIRCL_FORWARD_WINDOWS entry '%s' is not <position>=<bytes>[/<bytes>]", entry);
      return -1;
    }
    int peer = -1;
    for (int r = 0; r < e->world; ++r)
      if (e->positions[r] == position) peer = r;
    int lane = 0;
    for (char *save2 = NULL, *value = strtok_r(equals + 1, "/", &save2); value;
         value = strtok_r(NULL, "/", &save2), ++lane) {
      char *stop;
      unsigned long bytes = strtoul(value, &stop, 10);
      if (*stop || !*value || bytes > 0xFFFFFFFFul) {
        put_error(err, len, "LIBSIRCL_FORWARD_WINDOWS: '%s' toward position %ld is not a byte count", value, position);
        return -1;
      }
      if (lane >= MAX_LANES) {
        put_error(err, len, "LIBSIRCL_FORWARD_WINDOWS: the entry for position %ld has more than %d lanes", position,
                  MAX_LANES);
        return -1;
      }
      if (bytes && (bytes < chunk || bytes / chunk > FORWARD_MAX_CHUNKS)) {
        put_error(err, len, "LIBSIRCL_FORWARD_WINDOWS: the window of %lu bytes toward position %ld must be 0 or "
                  "hold 1 to %d chunks of SIRCL_FORWARD_CHUNK_BYTES (%" PRIu64 ")", bytes, position,
                  FORWARD_MAX_CHUNKS, chunk);
        return -1;
      }
      if (peer < 0 || peer == e->rank || lane >= e->lanes) continue;
      e->forward[peer][lane] = (uint32_t)bytes;
      if (bytes) e->forward_lanes += 1;
    }
  }
  return 0;
}


/* The window of this communicator's ring lanes toward its ring's next rank. LIBSIRCL_RING_WINDOW is the
 * process's layout's ring plan, the same for every communicator the process joins; for the layout's own
 * ring it is 0 where the next rank is a cable neighbor. A communicator whose ring closes over other lanes
 * (a split child, or a two-rank communicator of ranks the layout does not cable, such as pipeline stage
 * pairs i and i + 4 of a ring of eight) may have a ring next reached through relays, which the forward
 * windows name: its ring lanes then keep the smallest forward window toward that rank in flight, never
 * posting through relays unwindowed. A nonzero LIBSIRCL_RING_WINDOW is the planner's own value and is kept. */
SCCL_INTERNAL int ring_lane_window(sccl_engine *e, char *err, size_t len) {
  if (e->ring_window || e->ring_next < 0) return 0;
  uint32_t window = 0;
  for (int l = 0; l < e->lanes; ++l) {
    uint32_t lane = e->forward[e->ring_next][l];
    if (lane && (!window || lane < window)) window = lane;
  }
  if (!window) return 0;
  /* Never above the forward window: a forward window below one ring chunk leaves the ring lanes no window
   * within it, and the communicator is refused rather than posting past it. */
  if (window < RING_WINDOW_CHUNK) {
    put_error(err, len, "the ring lanes toward rank %d cross relays whose forward window (LIBSIRCL_FORWARD_WINDOWS) "
              "is %u bytes, below one %d-byte ring chunk", e->ring_next, window, RING_WINDOW_CHUNK);
    return -1;
  }
  window = window / RING_WINDOW_CHUNK * RING_WINDOW_CHUNK;
  if (window > RING_WINDOW_CHUNK * RING_WINDOW_MAX_CHUNKS) window = RING_WINDOW_CHUNK * RING_WINDOW_MAX_CHUNKS;
  e->ring_window = window;
  return 0;
}

/* LIBSIRCL_P2P_WINDOWS: <position>=<bytes>[/<bytes>],... the window of each of this process's lanes toward the
 * rank at that position for point-to-point channel items, the bytes posted and not yet delivered on the
 * lane's queue pair through relays (SIRCL's p2p_set_windows); positions outside the communicator are
 * ignored. tools/site_routes.py prints them from SIRCL's point-to-point budget (p2p/budget.py: the share of
 * every relay hairpin queue that the layout's collective session leaves). A lane counts as relayed when
 * LIBSIRCL_FORWARD_WINDOWS gives it a window; a peer some of whose relayed lanes have no point-to-point
 * window has no channel with this rank (bit p of p2p_out stays clear), so no item crosses relays
 * unwindowed. */
SCCL_INTERNAL int p2p_windows(sccl_engine *e, char *err, size_t len) {
  memset(e->p2p_window, 0, sizeof e->p2p_window);
  e->p2p_windowed = 0;
  const uint64_t chunk = e->shared.p2p_chunk;
  const char *text = sccl_env("LIBSIRCL_P2P_WINDOWS");
  if (text && *text) {
    char copy[1024];
    snprintf(copy, sizeof copy, "%s", text);
    for (char *save = NULL, *entry = strtok_r(copy, ",", &save); entry; entry = strtok_r(NULL, ",", &save)) {
      char *equals = strchr(entry, '=');
      char *end;
      long position = equals ? strtol(entry, &end, 10) : -1;
      if (!equals || end != equals || position < 0) {
        put_error(err, len, "LIBSIRCL_P2P_WINDOWS entry '%s' is not <position>=<bytes>[/<bytes>]", entry);
        return -1;
      }
      int peer = -1;
      for (int r = 0; r < e->world; ++r)
        if (e->positions[r] == position) peer = r;
      int lane = 0;
      for (char *save2 = NULL, *value = strtok_r(equals + 1, "/", &save2); value;
           value = strtok_r(NULL, "/", &save2), ++lane) {
        char *stop;
        unsigned long bytes = strtoul(value, &stop, 10);
        if (*stop || !*value || bytes > 0xFFFFFFFFul) {
          put_error(err, len, "LIBSIRCL_P2P_WINDOWS: '%s' toward position %ld is not a byte count", value, position);
          return -1;
        }
        if (lane >= MAX_LANES) {
          put_error(err, len, "LIBSIRCL_P2P_WINDOWS: the entry for position %ld has more than %d lanes", position,
                    MAX_LANES);
          return -1;
        }
        if (bytes && (bytes % PACK || bytes < chunk || bytes / chunk > P2P_MAX_WINDOW_CHUNKS)) {
          put_error(err, len, "LIBSIRCL_P2P_WINDOWS: the window of %lu bytes toward position %ld must be 0 or a "
                    "multiple of 16 holding 1 to %d chunks of SIRCL_P2P_CHUNK_BYTES (%" PRIu64 ")", bytes, position,
                    P2P_MAX_WINDOW_CHUNKS, chunk);
          return -1;
        }
        if (peer < 0 || peer == e->rank || lane >= e->lanes) continue;
        e->p2p_window[peer][lane] = (uint32_t)bytes;
        if (bytes) e->p2p_windowed += 1;
      }
    }
  }
  /* A lane is relayed when it has a forward window or LIBSIRCL_RELAYED_LANES marks it; a relayed lane without
   * a point-to-point window gives its pair no channel (SIRCL's budget refuses unwindowed relayed lanes). */
  uint8_t relayed[MAX_POSITIONS][MAX_LANES];
  if (relayed_lanes(relayed, err, len)) return -1;
  e->p2p_out = 0;
  for (int p = 0; p < e->world; ++p) {
    int ok = p != e->rank && (!e->shared.ring_only || p == e->ring_prev || p == e->ring_next);
    int position = e->positions[p];
    for (int l = 0; ok && l < e->lanes; ++l)
      if ((e->forward[p][l] || (position >= 0 && position < MAX_POSITIONS && relayed[position][l])) &&
          !e->p2p_window[p][l])
        ok = 0;
    if (ok) e->p2p_out |= 1u << p;
  }
  return 0;
}

/* -- routes and devices (hardware transport) -------------------------------------------------- */

/* SIRCL_PEER_ROUTES: <position>=<device>[/<device>],... naming the position of every other rank of the
 * communicator (`positions[r]` is rank r's), or only the ring neighbors (`ring_prev`, `ring_next`) under
 * LIBSIRCL_RING_ONLY=1; entries for positions outside the active peer set are ignored, so one map serves
 * every communicator a process joins and ring-only mode opens zero diagonal queue pairs. */
SCCL_INTERNAL int parse_routes(int world, int rank, const int *positions, int ring_only, int ring_prev, int ring_next,
                        route_table *t, char *err, size_t len) {
  const char *text = sccl_env("SIRCL_PEER_ROUTES");
  memset(t, 0, sizeof *t);
  for (int p = 0; p < MAX_WORLD; ++p)
    for (int l = 0; l < MAX_LANES; ++l) t->lane_device[p][l] = -1;
  if (!text || !*text) {
    put_error(err, len, "the verbs transport needs a route map: set SIRCL_PEER_ROUTES "
                        "(<peer>=<device>[/<device>],... for every %s)",
              ring_only ? "ring neighbor" : "other rank");
    return -1;
  }
  char names[MAX_POSITIONS][MAX_LANES][64];
  int counts[MAX_POSITIONS] = {0}, seen[MAX_POSITIONS] = {0};
  char copy[1024];
  snprintf(copy, sizeof copy, "%s", text);
  for (char *save = NULL, *entry = strtok_r(copy, ",", &save); entry; entry = strtok_r(NULL, ",", &save)) {
    char *equals = strchr(entry, '=');
    char *end;
    long peer = equals ? strtol(entry, &end, 10) : -1;
    if (!equals || end != equals || peer < 0 || peer >= MAX_POSITIONS || peer == positions[rank] || seen[peer]) {
      put_error(err, len,
                "SIRCL_PEER_ROUTES entry '%s' must name another position (0-%d, this rank's is %d) once as "
                "<position>=<device>",
                entry, MAX_POSITIONS - 1, positions[rank]);
      return -1;
    }
    seen[peer] = 1;
    char *devices = equals + 1;
    for (char *save2 = NULL, *dev = strtok_r(devices, "/", &save2); dev; dev = strtok_r(NULL, "/", &save2)) {
      while (*dev == ' ') ++dev;
      if (counts[peer] == MAX_LANES || !*dev || strlen(dev) >= 64) {
        put_error(err, len, "SIRCL_PEER_ROUTES gives position %ld 1 or 2 device names", peer);
        return -1;
      }
      snprintf(names[peer][counts[peer]++], 64, "%s", dev);
    }
  }
  for (int p = 0; p < world; ++p) {
    if (p == rank) continue;
    if (ring_only && p != ring_prev && p != ring_next) continue;
    int at = positions[p];
    if (!seen[at] || !counts[at]) {
      put_error(err, len, "SIRCL_PEER_ROUTES names no device toward %srank %d (position %d)",
                ring_only ? "ring neighbor " : "", p, at);
      return -1;
    }
    if (!t->lanes) t->lanes = counts[at];
    if (counts[at] != t->lanes) {
      put_error(err, len, "SIRCL_PEER_ROUTES gives rank %d (position %d) %d lanes and another rank %d", p, at,
                counts[at], t->lanes);
      return -1;
    }
    for (int l = 0; l < counts[at]; ++l) {
      int d = 0;
      while (d < t->n_devices && strcmp(t->devices[d], names[at][l])) ++d;
      if (d == t->n_devices) {
        if (t->n_devices == MAX_DEVICES) {
          put_error(err, len, "SIRCL_PEER_ROUTES names more than %d devices", MAX_DEVICES);
          return -1;
        }
        snprintf(t->devices[t->n_devices++], 64, "%s", names[at][l]);
      }
      t->lane_device[p][l] = d;
    }
  }
  return 0;
}

static int read_text(const char *path, char *out, size_t len) {
  FILE *f = fopen(path, "r");
  if (!f) return -1;
  size_t n = fread(out, 1, len - 1, f);
  fclose(f);
  out[n] = 0;
  while (n && (out[n - 1] == '\n' || out[n - 1] == ' ')) out[--n] = 0;
  return 0;
}

/* The single RoCE v2 IPv4-mapped GID of `device` port 1, restricted to entries
 * of the device's own interface when exactly one is visible (SIRCL roce_gid). */
static int resolve_gid_index(const char *root, const char *device, int *out, char *err, size_t len) {
  char path[512], netdev[128] = {0};
  snprintf(path, sizeof path, "%s/%s/device/net", root, device);
  DIR *dir = opendir(path);
  if (dir) {
    int count = 0;
    for (struct dirent *d = readdir(dir); d; d = readdir(dir)) {
      if (d->d_name[0] == '.') continue;
      if (++count == 1) snprintf(netdev, sizeof netdev, "%s", d->d_name);
    }
    closedir(dir);
    if (count != 1) netdev[0] = 0;
  }
  snprintf(path, sizeof path, "%s/%s/ports/1/gids", root, device);
  dir = opendir(path);
  if (!dir) {
    put_error(err, len, "%s port 1 has no readable GID table under %s", device, path);
    return -1;
  }
  int found = -1, matches = 0;
  for (struct dirent *d = readdir(dir); d; d = readdir(dir)) {
    char *end;
    long index = strtol(d->d_name, &end, 10);
    if (*end || end == d->d_name) continue;
    char gid[64], type[64], owner[128];
    snprintf(path, sizeof path, "%s/%s/ports/1/gids/%ld", root, device, index);
    if (read_text(path, gid, sizeof gid)) continue;
    if (strncmp(gid, "0000:0000:0000:0000:0000:ffff:", 30) || !strcmp(gid + 30, "0000:0000")) continue;
    snprintf(path, sizeof path, "%s/%s/ports/1/gid_attrs/types/%ld", root, device, index);
    if (read_text(path, type, sizeof type) || strcasecmp(type, "RoCE v2")) continue;
    if (netdev[0]) {
      snprintf(path, sizeof path, "%s/%s/ports/1/gid_attrs/ndevs/%ld", root, device, index);
      if (read_text(path, owner, sizeof owner) || strcmp(owner, netdev)) continue;
    }
    found = (int)index;
    ++matches;
  }
  closedir(dir);
  if (matches != 1) {
    put_error(err, len, "%s port 1 has %d RoCE v2 IPv4 GIDs%s%s; set SIRCL_GID_INDEX", device, matches,
              netdev[0] ? " on " : "", netdev);
    return -1;
  }
  *out = found;
  return 0;
}

SCCL_INTERNAL int gid_indices(route_table *t, char *err, size_t len) {
  const char *names[] = {"SIRCL_GID_INDEX", "NCCL_IB_GID_INDEX"};
  for (int i = 0; i < 2; ++i) {
    const char *text = sccl_env(names[i]);
    if (text && *text) {
      char *end;
      long value = strtol(text, &end, 10);
      if (*end || value < 0 || value > 255) {
        put_error(err, len, "%s=%s is outside 0-255", names[i], text);
        return -1;
      }
      for (int d = 0; d < t->n_devices; ++d) t->gid_index[d] = (int)value;
      return 0;
    }
  }
  const char *root = sccl_env("LIBSIRCL_SYSFS_INFINIBAND");
  if (!root || !*root) root = "/sys/class/infiniband";
  for (int d = 0; d < t->n_devices; ++d)
    if (resolve_gid_index(root, t->devices[d], &t->gid_index[d], err, len)) return -1;
  return 0;
}

/* The IB traffic class of the queue pairs: SIRCL_TRAFFIC_CLASS, else NCCL_IB_TC, else 0; a value that is not
 * an integer from 0 to 255 is refused, naming the variable. */
SCCL_INTERNAL int traffic_class(int *out, char *err, size_t len) {
  const char *names[] = {"SIRCL_TRAFFIC_CLASS", "NCCL_IB_TC"};
  *out = 0;
  for (int i = 0; i < 2; ++i) {
    const char *text = sccl_env(names[i]);
    if (text && *text) {
      uint64_t value;
      if (env_u64(names[i], 0, 0, 255, &value, err, len)) return -1;
      *out = (int)value;
      return 0;
    }
  }
  return 0;
}

/* Emulation: lane l of every connected peer leaves through this process's device emu<pid>.<l>. Under
 * LIBSIRCL_RING_ONLY=1 only ring neighbors (ring_prev, ring_next) are connected, leaving diagonal peers
 * unconnected (-1) so emulation exercises the same zero-diagonal-QP graph as bare ring hardware. */
SCCL_INTERNAL int emulated_routes(int world, int rank, int ring_only, int ring_prev, int ring_next, route_table *t,
                           char *err, size_t len) {
  uint64_t lanes;
  if (env_u64("LIBSIRCL_EMU_LANES", 1, 1, 2, &lanes, err, len)) return -1;
  memset(t, 0, sizeof *t);
  t->lanes = (int)lanes;
  t->n_devices = (int)lanes;
  if (sccl_emu_attach(err, len)) return -1;
  for (int d = 0; d < t->n_devices; ++d) {
    snprintf(t->devices[d], 64, "emu%d.%d", (int)getpid(), d);
    uint8_t gid[16] = {0xfe, 0x80};
    uint32_t pid = (uint32_t)getpid();
    gid[8] = (uint8_t)(pid >> 24);
    gid[9] = (uint8_t)(pid >> 16);
    gid[10] = (uint8_t)(pid >> 8);
    gid[11] = (uint8_t)pid;
    gid[15] = (uint8_t)(d + 1);
    if (sccl_emu_add_device(t->devices[d], gid) < 0) {
      put_error(err, len, "the emulation fabric refused device %s", t->devices[d]);
      return -1;
    }
    t->gid_index[d] = 0;
  }
  for (int p = 0; p < MAX_WORLD; ++p) {
    int connected = p < world && p != rank && (!ring_only || p == ring_prev || p == ring_next);
    for (int l = 0; l < MAX_LANES; ++l) t->lane_device[p][l] = (connected && l < t->lanes) ? l : -1;
  }
  return 0;
}

