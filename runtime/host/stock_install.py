"""``sparkring install --image REF --transport libsircl --plan -- RUNTIME_ARGUMENTS``: a stock vLLM or SGLang image on libsircl.

The option plans a deployment of an unmodified ARM64 vLLM or SGLang image
with libsircl, SIRCL's NCCL-compatible C library, as the NCCL of both
PyNccl and torch's ProcessGroupNCCL (``runtime/common/stock_image.py``).
Status: research-only. It plans and checks only:

1. It places the group on the recorded fabric as ``--transport libsircl``
   does (``libsircl.group``: pairs, paths and whole cycles of two to eight
   Sparks) and takes each rank's routing settings from libsircl's
   ``tools/site_routes.py``.
2. On every Spark of the group, over SSH and read-only, it inspects the image
   (``docker image inspect``; it never pulls), hashes the host build of
   libsircl named by ``--libsircl-library``, and runs the stock-image probe
   twice in network-less, read-only containers of the image: once for the
   image's facts and once with the planned ``VLLM_NCCL_SO_PATH`` or
   ``SGLANG_NCCL_SO_PATH`` and ``LD_PRELOAD`` for the library each caller
   binds. Every Spark must hold the same image and library bytes.
3. It refuses with every reason ``stock_image.preflight`` and
   ``stock_image.binding_problems`` give, or writes each rank's Compose file
   (and SparkRing's loader seccomp policy where the image's loader needs it)
   to ``<state>/stock/<name>/`` on Node A, with the commands that copy them
   to ``/var/lib/sparkring/stock/<name>/`` on each Spark and start and stop
   the containers.

The installer does not start, stop or switch a stock deployment, and
``sparkring status`` does not list it. Without ``--plan`` the option refuses.
"""
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import shlex

from runtime.common import installer, libsircl, loader_policy, stock_image, transport
from runtime.host.install_errors import NeedsInput

SPARK_DIRECTORY = "/var/lib/sparkring/stock"
_LIBRARY = re.compile(r"/[^\0]*/libsircl\.so\.([0-9]+\.[0-9]+\.[0-9]+)")


def _needs(message, field, details=None):
    raise NeedsInput(f"{message}. Nothing has been changed.", field=field, details=details)


def request(args):
    """``(reference, library path, version, model path)`` of a stock-image request, refusing what it cannot plan."""
    if args.transport != libsircl.BACKEND:
        _needs(f"--image {args.image} names a stock image, which runs only with --transport libsircl", "transport")
    if args.nccl is not None:
        _needs("--nccl applies to deployments on SIRCL; a stock image runs every collective on libsircl", "transport")
    if args.profile:
        _needs("--image REF runs the image's own vLLM or SGLang with the arguments after --; it takes no --profile",
               "profile")
    if not args.plan:
        _needs("The stock-image option is research-only and plans only: add --plan. It writes each rank's Compose "
               "file and the commands that start them", "plan")
    library = getattr(args, "libsircl_library", None)
    found = _LIBRARY.fullmatch(library or "")
    if not found:
        _needs("--libsircl-library names the host build of libsircl every Spark holds, an absolute path ending in "
               "libsircl.so.<version> (runtime/images/libsircl_layer.py host-library)", "libsircl_library")
    paths = args.model_path or []
    if len(paths) != 1 or "=" in paths[0] or not PurePosixPath(paths[0]).is_absolute():
        _needs("--model-path names one absolute directory that holds the model on every Spark", "model_path")
    return args.image, library, found.group(1), paths[0]


def _ssh(invoke, host, command, data=None):
    try:
        return invoke(host, command, data=data) if data is not None else invoke(host, command)
    except (RuntimeError, OSError) as error:
        raise NeedsInput(f"Spark {host} could not run {' '.join(command[:4])}: {error}. Nothing has been changed.",
                         field="image") from None


def survey(invoke, rows, reference, library, version, arguments, *, positions=None, ring_only=False):
    """Each Spark's image record, library digest, facts and binding, and the problems ``preflight`` finds.

    When ``arguments`` opt into SGLang's SIRCL-EP backend (``--moe-a2a-backend sircl``),
    every Spark's sibling ``libsircl_ep.so.<version>`` is also hashed and checked for
    presence and byte-equality across the group.
    """
    uses_sircl_ep = stock_image.sglang_uses_sircl_ep(arguments)
    ep_library = stock_image.ep_host_library_path(library, version) if uses_sircl_ep else None
    reports, problems = [], {}
    for rank, row in enumerate(rows):
        host = row["host"]
        image = json.loads(_ssh(invoke, host, ["sudo", "-n", "docker", "image", "inspect", reference]))[0]
        digest = _ssh(invoke, host, ["sha256sum", library]).split()[0]
        facts = stock_image.parse(_ssh(invoke, host, stock_image.probe_command(reference, library, version),
                                       data=stock_image.PROBE_SOURCE))
        found = list(stock_image.preflight(image, facts, arguments, size=len(rows), positions=positions,
                                           ring_only=ring_only))
        bound = None
        if not found:
            bound = stock_image.parse(_ssh(invoke, host, stock_image.probe_command(
                reference, library, version, environment=stock_image.binding_environment(image, version, facts),
                binding=True, shadow_paths=stock_image.nccl_shadow_paths(facts, version)),
                data=stock_image.PROBE_SOURCE))
            found = list(stock_image.binding_problems(bound, version, facts))
        ep_digest = None
        if ep_library is not None:
            try:
                ep_output = invoke(host, ["sha256sum", ep_library])
                parts = (ep_output or "").split()
                if not parts or not re.fullmatch(r"[0-9a-f]{64}", parts[0]):
                    raise RuntimeError(f"unexpected sha256sum output for {ep_library}")
                ep_digest = parts[0]
            except (RuntimeError, OSError) as error:
                found.append(
                    f"companion EP library {ep_library} is missing or unreadable ({error}); "
                    "stage both libsircl and libsircl_ep from runtime/images/libsircl_layer.py host-library"
                )
        if found:
            problems[f"rank {rank} ({host})"] = found
        report = {"host": host, "image": image, "library_sha256": digest, "facts": facts, "binding": bound}
        if ep_library is not None:
            report["ep_library_sha256"] = ep_digest
        reports.append(report)
    if len({report["image"]["Id"] for report in reports}) > 1:
        problems["image"] = ["the Sparks hold different images under " + reference]
    if len({report["library_sha256"] for report in reports}) > 1:
        problems["library"] = [f"the Sparks hold different bytes at {library}"]
    if ep_library is not None:
        ep_digests = {report["ep_library_sha256"] for report in reports if report.get("ep_library_sha256") is not None}
        if len(ep_digests) > 1:
            problems["ep_library"] = [f"the Sparks hold different bytes at {ep_library}"]
    return reports, problems


def plan(args, arguments, *, state, invoke):
    """Check a stock-image request on every Spark of its group and write each rank's Compose file."""
    reference, library, version, model = request(args)
    from runtime.host import controller, install_workflow, placement as placements, relays
    install_workflow.require_head()
    try:
        cluster = installer.read(Path(state) / "cluster.json")
    except OSError:
        _needs("Run sudo sparkring setup first: a stock image runs on the recorded fabric", "setup")
    document = install_workflow.recorded_fabric(state, cluster)
    ring_only = bool(getattr(args, "ring_only", False))
    reason = libsircl.fabric_unavailable(document, ring_only=ring_only)
    if reason:
        _needs(f"--transport libsircl cannot run here: {reason}", "transport")
    layout = placements.layout_of(cluster)
    try:
        placement = placements.parse(args.on, layout) if args.on else None
    except ValueError as error:
        _needs(str(error), "placement")
    positions = list(placement) if placement is not None else list(range(len(cluster["plan"]["spec"]["hosts"])))
    reserve_p2p = (not ring_only) and stock_image.sglang_needs_p2p_channels(list(arguments))
    try:
        group, devices, routes, planner = libsircl.group(
            document, positions, ring_only=ring_only, reserve_p2p=reserve_p2p,
        )
    except transport.TransportError as error:
        _needs(f"--transport libsircl cannot run on positions {positions}: {error}", "placement")
    reference_document = (relays.group_reference(state, cluster)
                          if (not ring_only and placements.relayed(layout, placement)) else None)
    site = controller.model_site(cluster, "stock-libsircl", "main", placement, fabric=reference_document)
    rows = site["hosts"]
    ring_positions = list(positions) if sorted(positions) == list(range(len(rows))) else list(range(len(rows)))
    reports, problems = survey(
        invoke, rows, reference, library, version, list(arguments), positions=ring_positions, ring_only=ring_only,
    )
    if problems:
        lines = [f"{where}: {problem}" for where, found in problems.items() for problem in found]
        _needs("The stock image cannot run with libsircl here: " + "; ".join(lines), "image",
               details={"problems": problems})
    image = reports[0]["image"]
    digest = reports[0]["library_sha256"]
    ep_digest = reports[0].get("ep_library_sha256")
    runtime = stock_image.framework(reports[0]["facts"])
    identity = {"image": image["Id"], "library": digest, "positions": positions, "model": model,
                "arguments": list(arguments), "fabric": document["id"]}
    if ring_only:
        identity["ring_only"] = True
    if ep_digest is not None:
        identity["ep_library"] = ep_digest
    name = "sr-stock-" + hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:12]
    spark_directory = f"{SPARK_DIRECTORY}/{name}"
    output = Path(state) / "stock" / name
    output.mkdir(parents=True, exist_ok=True)
    master = rows[0]["fabric_ip"]
    files, commands = {}, {"prepare": [], "start": [], "stop": []}
    for rank, (row, report) in enumerate(zip(rows, reports, strict=True)):
        spec = stock_image.rank_spec(image, report["facts"], list(arguments), name=name, reference=image["Id"],
                                     rank=rank, row=row, master=master, size=len(rows), routes=routes[rank],
                                     host_library=library, version=version, model_path=model,
                                     directory=spark_directory, positions=ring_positions, ring_only=ring_only)
        compose = f"compose.rank{rank}.yaml"
        files[compose] = stock_image.compose_text(spec, image["Id"])
        host = shlex.quote(row["host"])
        remote = f"{spark_directory}/{compose}"
        commands["prepare"].append(f"ssh {host} 'sudo install -d -m 0755 {spark_directory}/{stock_image.RECEIPTS}' && "
                                   f"ssh {host} 'sudo tee {remote} >/dev/null' < {output / compose}")
        if spec.security_opt:
            files["loader-seccomp.json"] = loader_policy.PROFILE.read_text(encoding="utf-8")
            commands["prepare"].append(f"ssh {host} 'sudo tee {spark_directory}/loader-seccomp.json >/dev/null' "
                                       f"< {output / 'loader-seccomp.json'}")
        commands["start"].append(f"ssh {host} 'sudo docker compose -f {remote} up -d'")
        commands["stop"].append(f"ssh {host} 'sudo docker compose -f {remote} down'")
    for file_name, text in files.items():
        (output / file_name).write_text(text, encoding="utf-8", newline="\n")
    result = {"schema": stock_image.SCHEMA, "state": "planned", "status": libsircl.STATUS, "name": name,
              "framework": runtime, "image": {"reference": reference, "id": image["Id"]},
              "library": {"path": library, "sha256": digest},
              "group": group, "positions": positions, "routes": routes, "planner": planner,
              "directory": {"node_a": str(output), "sparks": spark_directory}, "files": sorted(files),
              "commands": commands, "api_url": f"http://{rows[0]['fabric_ip']}:{stock_image.API_PORT}/v1",
              "preflight": [{"host": report["host"], "framework": stock_image.framework(report["facts"]),
                             "glibc": report["facts"].get("glibc"),
                             "cuda_driver_api": (report["facts"].get("cuda") or {}).get("driver_api"),
                             "vllm": (report["facts"].get("vllm") or {}).get("version"),
                             "sglang": (report["facts"].get("sglang") or {}).get("version"),
                             "torch": (report["facts"].get("torch") or {}).get("version"),
                             "torch_nccl": (report["binding"] or {}).get("torch_nccl_version"),
                             "torch_runtime_nccl": (report["binding"] or {}).get("torch_runtime_nccl_version")}
                            for report in reports]}
    if ep_digest is not None:
        result["ep_library"] = {"path": stock_image.ep_host_library_path(library, version), "sha256": ep_digest}
    (output / "plan.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8",
                                      newline="\n")
    return result


def lines(result):
    """What the plan prints."""
    group = result["group"]
    is_sglang = result.get("framework") == "sglang"
    label = "SGLang's PyNccl" if is_sglang else "vLLM's PyNccl"
    off_text = stock_image.SGLANG_OFF_TEXT if is_sglang else libsircl.OFF_TEXT
    printed = [f"Stock image {result['image']['reference']} ({result['image']['id'][7:19]}) on libsircl "
               f"({result['status']}): {label} and torch's ProcessGroupNCCL on {result['library']['path']}",
               f"  libsircl group: {group['name']} at positions {', '.join(map(str, group['positions']))}; "
               f"{group['lanes']} lanes per peer, {libsircl.relays_text(group)}",
               f"  Off: {off_text}; fail-stop on ({libsircl.FAIL_STOP_VARIABLE}=1)",
               f"  Files: {result['directory']['node_a']}; SparkRing does not start, stop or switch this deployment",
               "  Copy them to every Spark:"]
    printed += ["    " + command for command in result["commands"]["prepare"]]
    printed += ["  Start every rank:"] + ["    " + command for command in result["commands"]["start"]]
    printed += ["  Stop:"] + ["    " + command for command in result["commands"]["stop"]]
    return printed
