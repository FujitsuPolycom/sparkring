#!/usr/bin/env python3
"""CPU tests of tools/site_routes.py's point-to-point windows, against SIRCL's route planner and budget.

The tool imports SIRCL's package, so the tests need it: SIRCL_PACKAGE names the directory that holds
``sparkring_sircl`` (for example the implementation tree's ``spark_transport/sircl``). Without it every test
is skipped, so a host without SIRCL's tree still runs ``make check``; the tests never use another copy of the
package that happens to be importable.

Cases, two lanes each:

- path:4-7 without ``--ring-schedules``: all 6 relayed ordered pairs have a point-to-point window on every
  lane (3 channels); with it, the ring window of rank 3's ring lanes is reserved and 3 ordered pairs have none;
- ring:8 with the session's forward windows of today: none of the 40 relayed ordered pairs has a window;
  capped at one 32 KiB chunk (``--max-window 32768``), and with ``--session-share`` 0.25, 0.5 and 0.95, all 40
  do; at 0.95 every relayed session lane is one chunk smaller (32 to 96 KiB) and every channel window 32 KiB;
- ``--session-share 1`` prints exactly what the default prints; shares outside (0, 1] are refused;
- in every case, no relay hairpin queue holds more than its share (75 % of 512 KiB): the session's windows
  through it (forward windows, and with ``--ring-schedules`` the ring windows) plus the channels' windows;
  and, as the check's negative control, ``--p2p-reserve none`` on ring:8 overfills some queue;
- the files of tests/data equal the tool's output (ring:8 by default and with ``--p2p-reserve none``,
  path:0-3 by default; the channel emulation test runs every rank with them).
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = ROOT.parents[1]
FABRIC_PACKAGE = str(REPO_ROOT / "sparkring_fabric")
SHARE = 393216  # 75 % of SIRCL's 512 KiB hairpin queue (routes.RELAY_QUEUE_SHARE x DEFAULT_HAIRPIN_QUEUE)


def _clean_env() -> dict[str, str]:
    """Environment with no spark_transport/sircl on PYTHONPATH or SIRCL_PACKAGE."""
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "SIRCL_PACKAGE")}
    env["PYTHONIOENCODING"] = "utf-8"
    return env


def plan(*arguments: str) -> dict:
    process = subprocess.run([sys.executable, str(ROOT / "tools" / "site_routes.py"), *arguments, "--json"],
                             env=_clean_env(), capture_output=True, text=True, timeout=120)
    if process.returncode:
        raise AssertionError(f"site_routes.py {' '.join(arguments)}: {process.stderr}")
    return json.loads(process.stdout)


def windows(text: str) -> dict[int, list[int]]:
    """``<position>=<bytes>[/<bytes>],...`` as {position: [bytes per lane]}."""
    found = {}
    for entry in filter(None, text.split(",")):
        peer, _, values = entry.partition("=")
        found[int(peer)] = [int(value) for value in values.split("/")]
    return found


@unittest.skipUnless((Path(FABRIC_PACKAGE) / "sparkring_fabric").is_dir(),
                     "sparkring_fabric package directory is not present")
class SiteRoutesP2PTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if FABRIC_PACKAGE not in sys.path:
            sys.path.insert(0, FABRIC_PACKAGE)
        existing = sys.modules.get("sparkring_fabric")
        if existing is not None and getattr(existing, "__file__", None) is None:
            del sys.modules["sparkring_fabric"]
        from sparkring_fabric import routes

        cls.routes = routes

    def queues_within_share(self, result: dict, layout_text: str, ring_reserved: bool) -> None:
        """No relay queue holds more than its share: session windows (forward, and ring when reserved) plus the
        channels' windows of every lane through it."""
        routes = self.routes
        layout = routes.Layout.parse(layout_text)
        group = routes.derive_routes(layout, 2)
        maps = [group.route_map(rank) for rank in range(layout.world)]
        forward, p2p, ring = {}, {}, {}
        for row in result["ranks"]:
            rank, env = row["rank"], row["env"]
            for peer, lanes in windows(env.get("LIBSIRCL_FORWARD_WINDOWS", "")).items():
                for lane, value in enumerate(lanes):
                    forward[(rank, peer, lane)] = value
            for peer, lanes in windows(env.get("LIBSIRCL_P2P_WINDOWS", "")).items():
                for lane, value in enumerate(lanes):
                    p2p[(rank, peer, lane)] = value
            ring[rank] = int(env.get("LIBSIRCL_RING_WINDOW", "0"))
        reserved = {key: sum(forward.get(member, 0) for member in members)
                    for key, members in routes.relay_queues(layout, maps).items()}
        if ring_reserved:
            order = routes.chain_order(layout, maps)
            for key, members in routes.ring_queues(layout, maps, order).items():
                reserved[key] = max(reserved.get(key, 0), sum(ring[rank] for rank, _, _ in members))
        for key, members in routes.relay_queues(layout, maps).items():
            held = reserved.get(key, 0) + sum(p2p.get(member, 0) for member in members)
            self.assertLessEqual(held, SHARE, f"{layout_text}: relay queue {key} holds {held} bytes")

    def test_path_of_four_without_ring_schedules_gives_every_relayed_pair_a_channel(self):
        result = plan("--layout", "path:4-7", "--lanes", "2")
        self.assertEqual(result["p2p_relayed_pairs"], 6)
        self.assertEqual(result["p2p_unavailable"], [])
        self.assertFalse(result["ring_schedules"])
        for row in result["ranks"]:
            env = row["env"]
            relayed = set(windows(env.get("LIBSIRCL_FORWARD_WINDOWS", "")))
            granted = windows(env.get("LIBSIRCL_P2P_WINDOWS", ""))
            self.assertEqual(set(granted), relayed, f"rank {row['rank']}")
            self.assertTrue(all(value >= 32768 for lanes in granted.values() for value in lanes))
        self.queues_within_share(result, "path:4-7", ring_reserved=False)

    def test_path_of_four_with_ring_schedules_reserves_the_ring_window(self):
        result = plan("--layout", "path:4-7", "--lanes", "2", "--ring-schedules")
        self.assertTrue(result["ring_schedules"])
        self.assertEqual(sorted((a, b) for a, b, _ in result["p2p_unavailable"]), [(2, 0), (3, 0), (3, 1)])
        self.assertEqual(result["ranks"][3]["env"]["LIBSIRCL_RING_WINDOW"], "393216")
        self.queues_within_share(result, "path:4-7", ring_reserved=True)

    def test_ring_of_eight_today_leaves_no_relayed_pair_a_channel(self):
        result = plan("--layout", "ring:8", "--lanes", "2")
        self.assertEqual(result["p2p_relayed_pairs"], 40)
        self.assertEqual(len(result["p2p_unavailable"]), 40)
        self.assertTrue(all("LIBSIRCL_P2P_WINDOWS" not in row["env"] for row in result["ranks"]))
        self.queues_within_share(result, "ring:8", ring_reserved=False)

    def test_ring_of_eight_with_session_windows_of_one_chunk_gives_all_forty(self):
        for arguments in (("--max-window", "32768"), ("--session-share", "0.25"), ("--session-share", "0.5"),
                          ("--session-share", "0.95")):
            with self.subTest(arguments=arguments):
                result = plan("--layout", "ring:8", "--lanes", "2", *arguments)
                self.assertEqual(result["p2p_relayed_pairs"], 40)
                self.assertEqual(result["p2p_unavailable"], [])
                forward = {value for row in result["ranks"]
                           for lanes in windows(row["env"].get("LIBSIRCL_FORWARD_WINDOWS", "")).values()
                           for value in lanes}
                self.assertEqual(min(forward), 32768)
                if arguments in (("--max-window", "32768"), ("--session-share", "0.25")):
                    self.assertEqual(forward, {32768})
                if arguments == ("--session-share", "0.95"):
                    self.assertEqual(forward, {32768, 65536, 98304})
                    granted = {value for row in result["ranks"]
                               for lanes in windows(row["env"].get("LIBSIRCL_P2P_WINDOWS", "")).values()
                               for value in lanes}
                    self.assertEqual(granted, {32768})
                self.queues_within_share(result, "ring:8", ring_reserved=False)

    def test_the_share_check_sees_queues_that_reserve_nothing_for_the_session(self):
        # Negative control: --p2p-reserve none sizes the channels as the only relayed traffic, so the session's
        # forward windows and the channels' windows together exceed some relay queue's share.
        result = plan("--layout", "ring:8", "--lanes", "2", "--p2p-reserve", "none")
        with self.assertRaises(AssertionError):
            self.queues_within_share(result, "ring:8", ring_reserved=False)

    def test_a_session_share_of_one_is_the_default(self):
        for layout in ("path:4-7", "ring:8"):
            with self.subTest(layout=layout):
                default = plan("--layout", layout, "--lanes", "2")
                whole = plan("--layout", layout, "--lanes", "2", "--session-share", "1")
                self.assertEqual(default["ranks"], whole["ranks"])
                self.assertEqual(default["p2p_unavailable"], whole["p2p_unavailable"])

    def test_session_shares_outside_zero_to_one_are_refused(self):
        for value in ("0", "1.5", "-0.25"):
            with self.subTest(value=value):
                process = subprocess.run([sys.executable, str(ROOT / "tools" / "site_routes.py"), "--layout", "ring:8",
                                          "--session-share", value],
                                         env=_clean_env(), capture_output=True, text=True,
                                         timeout=120)
                self.assertEqual(process.returncode, 2)
                self.assertIn("--session-share", process.stderr)

    def test_relayed_lanes_are_printed_without_any_window(self):
        """With --max-window 0 no forward or point-to-point window is printed, and every rank with a relayed
        lane still gets LIBSIRCL_RELAYED_LANES, marking exactly the lanes SIRCL's routes send through relays."""
        result = plan("--layout", "path:0-3", "--lanes", "2", "--max-window", "0")
        group = self.routes.derive_routes(self.routes.Layout.parse("path:0-3"), 2)
        for row in result["ranks"]:
            rank, env = row["rank"], row["env"]
            self.assertNotIn("LIBSIRCL_FORWARD_WINDOWS", env)
            self.assertNotIn("LIBSIRCL_P2P_WINDOWS", env)
            want = {peer: [1 if lane.relays else 0 for lane in group.lanes_to(rank, peer)]
                    for peer in range(4) if peer != rank}
            want = {peer: flags for peer, flags in want.items() if any(flags)}
            self.assertTrue(want, rank)
            self.assertEqual(windows(env.get("LIBSIRCL_RELAYED_LANES", "")), want, rank)

    def test_windows_keep_to_the_native_caps(self):
        """With small chunks SIRCL's planner gives windows of more chunks than the native layers accept; the
        tool lowers them to the caps: forward windows to 60 chunks, point-to-point windows to 120."""
        def printed(result, name):
            return [value for row in result["ranks"] for lanes in windows(row["env"].get(name, "")).values()
                    for value in lanes if value]
        forward = printed(plan("--layout", "ring:8", "--lanes", "2", "--chunk", "1024"), "LIBSIRCL_FORWARD_WINDOWS")
        self.assertTrue(forward)
        self.assertLessEqual(max(forward), 60 * 1024)
        self.assertTrue(all(value % 1024 == 0 for value in forward))
        p2p = printed(plan("--layout", "ring:8", "--lanes", "2", "--p2p-chunk", "1024", "--p2p-reserve", "none"),
                      "LIBSIRCL_P2P_WINDOWS")
        self.assertTrue(p2p)
        self.assertLessEqual(max(p2p), 120 * 1024)

    def test_a_plan_that_overfills_a_relay_queue_is_refused(self):
        """SIRCL gives every relayed lane at least one chunk; with 64 KiB chunks on path:0-7 the lanes through
        one relay queue then hold more than its share, and the tool refuses the plan, naming the queue."""
        process = subprocess.run([sys.executable, str(ROOT / "tools" / "site_routes.py"), "--layout", "path:0-7",
                                  "--lanes", "2", "--chunk", "65536"],
                                 env=_clean_env(), capture_output=True, text=True,
                                 timeout=120)
        self.assertEqual(process.returncode, 1, process.stdout)
        self.assertIn("above its share of 393216", process.stderr)
        self.assertEqual(process.stdout, "")

    def test_the_data_files_are_the_tools_output(self):
        for name, arguments in (("site_routes_ring8_l2.json", ("--layout", "ring:8")),
                                ("site_routes_ring8_l2_p2p_alone.json", ("--layout", "ring:8", "--p2p-reserve", "none")),
                                ("site_routes_path0-3_l2.json", ("--layout", "path:0-3"))):
            with self.subTest(file=name):
                recorded = json.loads((ROOT / "tests" / "data" / name).read_text())
                self.assertEqual(recorded, plan(*arguments, "--lanes", "2"))

    def test_ring_only_emits_neighbor_routes_without_relays(self):
        for lanes in (1, 2):
            with self.subTest(lanes=lanes):
                result = plan("--layout", "ring:8", "--lanes", str(lanes), "--ring-only")
                self.assertTrue(result["ring_only"])
                self.assertEqual(result["ring_problems"], [])
                order = result["chain_order"]
                self.assertEqual(len(order), 8)
                for row in result["ranks"]:
                    rank, env = row["rank"], row["env"]
                    idx = order.index(rank)
                    expected_neighbors = {order[(idx - 1) % 8], order[(idx + 1) % 8]}
                    entries = dict(item.split("=", 1) for item in env["SIRCL_PEER_ROUTES"].split(","))
                    self.assertEqual({int(k) for k in entries}, expected_neighbors)
                    for devices in entries.values():
                        self.assertEqual(len(devices.split("/")), lanes)
                    self.assertEqual(env["LIBSIRCL_RING_ONLY"], "1")
                    self.assertEqual(env["LIBSIRCL_RING_WINDOW"], "0")
                    for forbidden in ("LIBSIRCL_RELAYED_LANES", "LIBSIRCL_FORWARD_WINDOWS",
                                      "SIRCL_FORWARD_CHUNK_BYTES", "LIBSIRCL_P2P_WINDOWS", "SIRCL_P2P_CHUNK_BYTES"):
                        self.assertNotIn(forbidden, env)

    def test_ring_only_refuses_relayed_closing_edge(self):
        process = subprocess.run([sys.executable, str(ROOT / "tools" / "site_routes.py"), "--layout", "path:0-3",
                                  "--lanes", "2", "--ring-only"],
                                 env=_clean_env(), capture_output=True, text=True,
                                 timeout=120)
        self.assertEqual(process.returncode, 1, process.stdout)
        self.assertIn("--ring-only", process.stderr)
        self.assertEqual(process.stdout, "")

    def test_runs_without_sparkring_sircl_on_sys_path(self):
        """site_routes.py depends only on sparkring_fabric and never imports sparkring_sircl."""
        script = (
            "import importlib.util, json, sys\n"
            "class BlockSircl:\n"
            "    def find_spec(self, fullname, path, target=None):\n"
            "        if fullname == 'sparkring_sircl' or fullname.startswith('sparkring_sircl.'):\n"
            "            raise AssertionError(f'unexpected import of {fullname}')\n"
            "        return None\n"
            "sys.meta_path.insert(0, BlockSircl())\n"
            "assert not any('spark_transport/sircl' in p.replace('\\\\', '/') for p in sys.path)\n"
            f"spec = importlib.util.spec_from_file_location('site_routes', {str(ROOT / 'tools' / 'site_routes.py')!r})\n"
            "mod = importlib.util.module_from_spec(spec)\n"
            "spec.loader.exec_module(mod)\n"
            "rc = mod.main(['--layout', 'ring:8', '--lanes', '2', '--json'])\n"
            "assert rc == 0, rc\n"
            "assert 'sparkring_sircl' not in sys.modules\n"
            "assert 'sparkring_fabric.routes' in sys.modules\n"
        )
        process = subprocess.run([sys.executable, "-I", "-c", script], env=_clean_env(),
                                 capture_output=True, text=True, timeout=120)
        self.assertEqual(process.returncode, 0, process.stderr)
        payload = json.loads(process.stdout)
        self.assertEqual(payload["layout"], "ring:8")
        self.assertEqual(len(payload["ranks"]), 8)


if __name__ == "__main__":
    unittest.main(verbosity=2)
