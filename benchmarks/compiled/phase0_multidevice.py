"""Phase 0: JAX batch throughput on CPU when sharding runs across host devices.

XLA runs a vmapped batch on one CPU core. Splitting the CPU into several XLA
devices and sharding the batch axis across them uses all cores.

    python benchmarks/compiled/phase0_multidevice.py
"""

import os

N_DEV = os.cpu_count() or 1
os.environ.setdefault("JAX_ENABLE_X64", "1")
os.environ["XLA_FLAGS"] = f"--xla_force_host_platform_device_count={N_DEV}"

import jax  # noqa: E402
import numpy as np  # noqa: E402
from jax.sharding import NamedSharding  # noqa: E402
from jax.sharding import PartitionSpec as Pspec  # noqa: E402
from phase0_backend_spike import (  # noqa: E402
    PARAM_ORDER,
    batched,
    first_call,
    jx_simulate,
    make_forcing,
    make_params,
    make_state0,
    nb_run_batch,
    timeit,
)

if __name__ == "__main__":
    devs = jax.devices()
    mesh = jax.make_mesh((len(devs),), ("runs",))
    shard = NamedSharding(mesh, Pspec("runs"))
    print(f"{len(devs)} host devices")
    print(
        f"{'C':>4} {'N':>6} {'jax vmap 1dev ms/run':>21} {'jax sharded ms/run':>19} "
        f"{'numba prange ms/run':>20}"
    )
    for C, N in [(1, 1000), (10, 200), (10, 1000)]:
        N = (N // len(devs)) * len(devs)
        prm, f = make_params(C), make_forcing(C)
        st = make_state0(prm)
        bp, bs = batched(prm, N), batched(st, N, vary=())
        fn = jax.jit(jax.vmap(jx_simulate, in_axes=(0, 0, None)))
        first_call(lambda: fn(bp, bs, f))
        t1 = timeit(lambda: fn(bp, bs, f), repeat=2)
        # Explicit sharding: each device vmaps over its own slice of the batch.
        sharded = jax.jit(
            jax.shard_map(
                jax.vmap(jx_simulate, in_axes=(0, 0, None)),
                mesh=mesh,
                in_specs=(Pspec("runs"), Pspec("runs"), Pspec()),
                out_specs=Pspec("runs"),
                check_vma=False,  # constant loop carries inside the kernel
            )
        )
        sp = jax.device_put(bp, shard)
        ss = jax.device_put(bs, shard)
        first_call(lambda: sharded(sp, ss, f))
        t2 = timeit(lambda: sharded(sp, ss, f), repeat=2)
        np.testing.assert_allclose(
            np.asarray(sharded(sp, ss, f)), np.asarray(fn(bp, bs, f)), rtol=1e-12
        )
        args = [bp[k] for k in PARAM_ORDER] + [
            bs[k] for k in ("soil", "land", "gw", "river")
        ]
        nb_run_batch(f, *args)
        t3 = timeit(lambda: nb_run_batch(f, *args), repeat=2)
        print(
            f"{C:>4} {N:>6} {t1 / N * 1e3:>21.3f} {t2 / N * 1e3:>19.3f} "
            f"{t3 / N * 1e3:>20.3f}"
        )
