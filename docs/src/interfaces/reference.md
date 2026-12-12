# [Reference](@id reference-interfaces)

This page documents the C and Fortran API of `libkrylov`. The [overview](@ref overview-interfaces) introduces the library with a first example, and the [C interface](@ref c-interface) and [Fortran interface](@ref fortran-interface) pages contain complete programs.

## [API overview](@id ref-api-overview)

```c
// Callback signature: computes y = A * x, y = Aᴴ * x or y = M⁻¹ * x
typedef void (*KrylovMatvec)(const void *x, void *y, void *userdata);

// Library version (same values as the KRYLOV_VERSION_* macros)
void krylov_get_version(int *major, int *minor, int *patch);

// Workspace options (memory, window), see Options below
KrylovWorkspaceOptions krylov_default_workspace_options(void);

int krylov_workspace_create(KrylovSolverType solver,   // KRYLOV_CG, KRYLOV_GMRES, ...
                            int m, int n,
                            KrylovDataType dtype,      // KRYLOV_FLOAT64, ...
                            KrylovDeviceType device,   // KRYLOV_CPU
                            const KrylovWorkspaceOptions *wopts, // NULL = defaults
                            void **ws);

// Solve options (atol, rtol, itmax, ...), see Options below
KrylovOptions krylov_default_options(void);

int krylov_solve(void *ws,
                 KrylovMatvec matvec_A,   // required
                 KrylovMatvec matvec_At,  // NULL if not needed
                 KrylovMatvec matvec_M,   // left/centered preconditioner, NULL = none
                 KrylovMatvec matvec_N,   // right preconditioner,         NULL = none
                 const void *b,           // right-hand side
                 const void *c,           // second right-hand side, NULL if not needed
                 void *userdata,
                 const KrylovOptions *opts); // NULL = solver defaults

int    krylov_get_x(void *ws, void *x, int n);
int    krylov_get_y(void *ws, void *y, int m);
int    krylov_is_solved(void *ws);         // 1 = converged
int    krylov_niter(void *ws);
double krylov_elapsed_time(void *ws);
int    krylov_warm_start(void *ws, const void *x0, int n);
int    krylov_warm_start2(void *ws, const void *x0, const void *y0, int nx, int ny);
int    krylov_workspace_free(void *ws);
```

The block solvers have their own set of functions, described in [Block Krylov solvers](@ref ref-block).

## [Workspace lifetime](@id ref-lifetime)

`krylov_workspace_create` is the only function that allocates memory, and `krylov_workspace_free` the only one that releases it. In between, `krylov_solve` and the accessors can be called any number of times. For example, solve `A x = b₁` and then `A x = b₂` with the same workspace, which reuses its internal vectors. After `krylov_workspace_free`, the handle is invalid and must not be used. Free each workspace exactly once, otherwise its internal storage, which can be large, is never released.

## [The matvec callbacks](@id ref-callbacks)

A callback receives three raw pointers and returns nothing:

```c
void matvec(const void *x, void *y, void *userdata);
```

- `x` is the input vector (read-only). `y` is the output vector you must fill. `userdata` is the opaque pointer you handed to `krylov_solve`, forwarded unchanged to every callback. Use it to carry whatever your product needs (the matrix, problem sizes, scratch buffers).
- Both vectors point to arrays of the element type you chose at creation (`double`, `float`, `double _Complex`, `float _Complex`). Cast them accordingly before use.
- The library owns `x` and `y`. Do not keep, free, or resize them. They are valid only for the duration of the call.

The four slots play different roles, and their vector lengths follow the operator shape (`m` rows, `n` columns):

| Slot        | Computes      | `x` length | `y` length | When to pass |
|-------------|---------------|:----------:|:----------:|--------------|
| `matvec_A`  | `y = A * x`   | `n`        | `m`        | always (required) |
| `matvec_At` | `y = Aᴴ * x`  | `m`        | `n`        | solvers that use the adjoint |
| `matvec_M`  | `y = M⁻¹ * x` | `m`        | `m`        | preconditioning (centered for symmetric solvers, left otherwise) |
| `matvec_N`  | `y = N⁻¹ * x` | `n`        | `n`        | right preconditioning (non-symmetric solvers) |

For square systems `m == n`, so all these lengths coincide. This is the common case (CG, GMRES). The distinction matters for least-squares and least-norm solvers, where `A` is rectangular.

!!! note "GPMR is special"
    For `KRYLOV_GPMR` the second callback slot is not the adjoint of `A`. It is a separate operator `B` (size `n × m`) used by the block formulation `[0 A; B 0]`. Pass the product of `B` where `matvec_At` would normally go.

## [Data types and precision](@id ref-datatypes)

A workspace is created for one element type, selected with `KrylovDataType`:

| Enum               | C type            | Fortran type                | Julia type   |
|--------------------|-------------------|-----------------------------|--------------|
| `KRYLOV_FLOAT32`   | `float`           | `real(c_float)`             | `Float32`    |
| `KRYLOV_FLOAT64`   | `double`          | `real(c_double)`            | `Float64`    |
| `KRYLOV_COMPLEX32` | `float _Complex`  | `complex(c_float_complex)`  | `ComplexF32` |
| `KRYLOV_COMPLEX64` | `double _Complex` | `complex(c_double_complex)` | `ComplexF64` |

All the arrays exchanged with the library must have this element type. This applies to `b`, `c`, `x0`, the vectors of the callbacks, and the destinations of `krylov_get_x` and `krylov_get_y`. Complex numbers are stored as interleaved real and imaginary parts, as in C99, Fortran and Julia, so no conversion is needed. The only device available is `KRYLOV_CPU`.

## [Choosing a solver](@id ref-choosing)

`KrylovSolverType` lists the available solvers (`KRYLOV_CG`, `KRYLOV_GMRES`, and so on). The arguments of `krylov_solve` depend on three properties of the solver.

### Adjoint

The solvers in the right column need `matvec_At`. Pass `NULL` for the others.

| Pass `NULL` for `matvec_At` | Provide `matvec_At` |
|-----------------------------|---------------------|
| CG, CR, CAR, MINRES, MINRES-QLP, MINARES, SYMMLQ, GMRES, FGMRES, FOM, DIOM, DQGMRES, BiCGSTAB, CGS | BiLQ, QMR, BiLQR, TriLQR, USYMLQ, USYMQR, USYMLQR, TriCG, TriMR, LSLQ, LSQR, LSMR, CGLS, CRLS, CGNE, CRMR, CRAIG, CRAIGMR, LNLQ, GPMR\* |

\* GPMR uses that slot for `B`, not `Aᴴ` (see [the matvec callbacks](@ref ref-callbacks)).

### Second right-hand side

TriCG, TriMR, BiLQR, TriLQR, USYMLQ, USYMQR, USYMLQR and GPMR require a second right-hand side `c`. Pass `NULL` for `c` with the other solvers.

### Second solution

`krylov_get_y` returns the second solution of the solvers TriCG, TriMR, USYMLQR, GPMR, BiLQR, TriLQR, CRAIG, CRAIGMR and LNLQ. This solution has length `n` for TriCG, TriMR and USYMLQR, and length `m` for the others. For every other solver, `krylov_get_y` returns `-2`.

## [Options](@id ref-options)

There are two option structs, used at different times:

| Struct | Passed to | Fields |
|--------|-----------|--------|
| `KrylovWorkspaceOptions` | `krylov_workspace_create` | `memory`, `window` |
| `KrylovOptions` | `krylov_solve` | `atol`, `rtol`, `itmax`, `verbose`, `lambda`, `tau`, `nu`, `timemax`, `radius`, `restart`, `reorthogonalization`, `linesearch` |

Initialize each struct with its `krylov_default_*` function, then change only the fields you need. In the default values, `0` for an integer and `NaN` for a floating-point number mean that the solver uses its own default. A solver ignores the fields that do not apply to it. Setting `lambda` for CG, for example, has no effect.

### Workspace options

The fields of `KrylovWorkspaceOptions` determine the size of the internal storage, so they are given when the workspace is created:

- `memory`, default `20`. Its meaning depends on the solver:
  - DIOM and DQGMRES are limited-memory methods. `memory` is the number of previous basis vectors against which a new vector is orthogonalized, so it changes the iterates.
  - GMRES, FGMRES, FOM and GPMR keep the whole basis. `memory` only sets the initial size of the storage, which grows when needed. It affects performance, not the iterates. For restarted GMRES(k), use the solve option `restart`.
- `window`, the number of past residuals used by the residual-norm estimate of MINRES, SYMMLQ, LSQR, LSMR and LSLQ, default `5`.

### Solve options

The fields of `KrylovOptions` are given to `krylov_solve`:

- `atol`, `rtol`, the absolute and relative stopping tolerances. `NaN` falls back to `√eps(T)` for the chosen precision.
- `itmax`, the iteration cap. `0` falls back to the solver default (a small multiple of the problem size).
- `timemax`, a time limit in seconds, used by every solver. The solve stops once it is exceeded. `NaN` means no limit.
- `verbose`. `0` is silent, a positive value prints convergence information every `verbose` iterations.
- `lambda`, a shift or a regularization parameter, `0.0` for none. For the least-squares and least-norm solvers (LSQR, LSMR, CGLS, CRLS, LNLQ, LSLQ, CRAIG, CRAIGMR) it is the Tikhonov parameter. For the symmetric solvers (MINRES, MINRES-QLP, SYMMLQ, MINARES) it shifts the system to `(A + lambda·I) x = b`.
- `radius`, a trust-region constraint `‖x‖ ≤ radius` for CG, CR, CGLS, CRLS, LSQR and LSMR. `0.0` (default) means unconstrained. With `radius > 0`, the step stops on the trust-region boundary, as needed in trust-region methods for optimization.
- `linesearch`, set to `1` to detect nonpositive curvature and stop on it (CG, CR, MINRES, MINRES-QLP). It cannot be combined with `radius > 0`.
- `restart`, set to `1` to restart GMRES, FGMRES, FOM and `block_gmres` every `memory` iterations. This is the restarted method GMRES(k), with `k` the `memory` field of `KrylovWorkspaceOptions`.
- `reorthogonalization`, set to `1` to reorthogonalize the Krylov basis (GMRES, FGMRES, FOM, DIOM, DQGMRES, GPMR, `block_gmres`). Each iteration costs more, but the basis stays closer to orthogonal in floating-point arithmetic.
- `tau`, `nu`, the diagonal scalings of the saddle-point system solved by TriCG and TriMR. `NaN` falls back to `1.0` and `-1.0` respectively.

```c
// DQGMRES truncated to the 10 most recent Krylov basis vectors
KrylovWorkspaceOptions wopts = krylov_default_workspace_options();
wopts.memory = 10;
krylov_workspace_create(KRYLOV_DQGMRES, n, n, KRYLOV_FLOAT64, KRYLOV_CPU, &wopts, &ws);
```

## [Return codes](@id ref-return-codes)

All functions return an `int`, except `krylov_elapsed_time`, which returns a `double`:

| Function | Success | Other values |
|----------|:-------:|--------------|
| `krylov_workspace_create` | `0` | `-1` internal error, `-2` invalid `solver` or `dtype` |
| `krylov_solve` | `0` | `-1` error during the solve |
| `krylov_get_x` | `0` | `-1` error (bad handle or size) |
| `krylov_get_y` | `0` | `-1` error, `-2` solver has a single solution |
| `krylov_warm_start` | `0` | `-1` error, `-2` solver does not support warm start |
| `krylov_warm_start2` | `0` | `-1` error, `-2` solver has a single solution |
| `krylov_workspace_free` | `0` | `1` handle not found |
| `krylov_is_solved` | `1` converged | `0` not converged, `-1` error |
| `krylov_niter` | iteration count | `-1` error |
| `krylov_elapsed_time` | seconds (`double`) | `-1.0` error |

The block functions (`krylov_block_*`) follow the same conventions.

Check the return codes of `krylov_workspace_create` and `krylov_solve` before reading the results. A nonzero return code from `krylov_solve` means that the solve failed. If it returned `0`, `krylov_is_solved` tells whether the solver converged. A value of `0` means that it stopped before reaching the tolerances, for example after `itmax` iterations.

## [Error handling and safety](@id ref-errors)

Errors are only reported through the return codes. An exception raised in Julia during a call is caught and turned into the return code `-1`, so it never crosses the C boundary. Its message is not reported.

The library cannot detect the following errors, which are the responsibility of the caller:

- Buffers that are too small. The library assumes that `b` and the callback buffers have the dimensions given when the workspace was created. A shorter buffer leads to an out-of-bounds access, with undefined behavior.
- A crash inside a callback. The callbacks are native code of the caller, so a segmentation fault there stops the whole process, and Julia cannot catch it.

### Thread safety

The library is not thread-safe, because workspaces are recorded in global tables. `krylov_workspace_create` and `krylov_workspace_free` must not run at the same time as any other call to `libkrylov`. Solves on different workspaces can run in different threads, provided that no workspace is created or freed meanwhile and that the callbacks are thread-safe.

## [Warm start](@id ref-warm-start)

To start a solve from an initial guess `x0`, call `krylov_warm_start(ws, x0, n)` before `krylov_solve`. The guess is copied into the workspace and used by the next solve only. Solvers that do not support warm starts return `-2`.

The solvers with two solutions (TriCG, TriMR, GPMR, BiLQR, TriLQR, USYMLQR) take an initial guess for both unknowns through `krylov_warm_start2(ws, x0, y0, nx, ny)`. Here `x0` has the size of the primal solution (`krylov_get_x`) and `y0` the size of the dual one (`krylov_get_y`). Calling it on a single-solution solver returns `-2`. See [Warm-start](@ref warm-start) for the underlying mechanism.

## [Preconditioning](@id ref-preconditioning)

Preconditioners are passed in the `matvec_M` and `matvec_N` arguments, or `NULL` for none. A preconditioner callback applies the inverse. It computes `y = M⁻¹ x`, that is, it solves `M y = x`, and not `M x`. As for the operator, any method can be used, such as an incomplete factorization, a sparse approximate inverse or a multigrid cycle. The meaning of the two arguments depends on the solver:

- The symmetric solvers (CG, CR, CAR, MINRES, MINRES-QLP, SYMMLQ, MINARES) take one centered preconditioner in `matvec_M`. `M` must be symmetric positive definite, so that the preconditioned system remains symmetric. `matvec_N` is ignored. The vectors have length `n` (the system is square, `m = n`).
- The non-symmetric solvers (GMRES, FGMRES, FOM, DIOM, DQGMRES, BiCGSTAB, CGS, BiLQ, QMR, and `block_gmres`) take a left preconditioner in `matvec_M` and a right preconditioner in `matvec_N`, both on vectors of length `n`. Giving both results in split preconditioning.

### Least-squares and least-norm solvers

These solvers follow the convention of Krylov.jl, with two preconditioners `M = E⁻¹` (acting on the `m`-dimensional data space) and `N = F⁻¹` (the `n`-dimensional solution space):

| Solvers | `matvec_M` | `matvec_N` |
|---------|-----------|-----------|
| LSQR, LSMR, LSLQ, CRAIG, CRAIGMR, LNLQ | `E⁻¹`, length `m` | `F⁻¹`, length `n` |
| CGLS, CRLS (normal equations) | one preconditioner, length `n` | not used |
| CGNE, CRMR (normal equations) | not used | one preconditioner, length `n` |

For LSQR, LSMR, LSLQ, CRAIG, CRAIGMR and LNLQ, `M` weights the residual norm and `N` the solution norm. The normal-equations methods operate directly on `AᴴA` (CGLS, CRLS) or `AAᴴ` (CGNE, CRMR). They take a single preconditioner on the `n`-space, through `matvec_M` for CGLS and CRLS, and through `matvec_N` for CGNE and CRMR.

!!! note "Solvers with two right-hand sides"
    Preconditioning is not exposed yet for GPMR, which has its own `C, D, E, F` operators, and for the other solvers with two right-hand sides (TriCG, TriMR, BiLQR, TriLQR, USYMLQ, USYMQR, USYMLQR). `matvec_M` and `matvec_N` are ignored for these solvers.

See [Preconditioners](@ref preconditioners) for guidance on choosing one.

## [Block Krylov solvers](@id ref-block)

`block_gmres` and `block_minres` solve a system with several right-hand sides at once, `A X = B`, where `B` and `X` are blocks of size `m×p` and `n×p`. They have their own functions, which follow the same pattern as the others:

```c
typedef enum { KRYLOV_BLOCK_GMRES = 0, KRYLOV_BLOCK_MINRES = 1 } KrylovBlockSolverType;

// Block matvec: computes Y = A * X or Y = M⁻¹ * X for a block of p columns.
//   X : input  block (n*p, column-major)
//   Y : output block (m*p, column-major)
//   p : number of columns
typedef void (*KrylovBlockMatvec)(const void *X, void *Y, int p, void *userdata);

int    krylov_block_workspace_create(KrylovBlockSolverType solver, int m, int n, int p,
                                     KrylovDataType dtype, KrylovDeviceType device,
                                     const KrylovWorkspaceOptions *wopts, void **ws);
int    krylov_block_solve(void *ws, KrylovBlockMatvec matvec_A,
                          KrylovBlockMatvec matvec_M,  // left (block_gmres) or centered (block_minres), NULL = none
                          KrylovBlockMatvec matvec_N,  // right (block_gmres only), NULL = none
                          const void *B, void *userdata, const KrylovOptions *opts);
int    krylov_block_get_X(void *ws, void *X, int n, int p);
int    krylov_block_is_solved(void *ws);
int    krylov_block_niter(void *ws);
double krylov_block_elapsed_time(void *ws);
int    krylov_block_warm_start(void *ws, const void *X0, int n, int p);
int    krylov_block_workspace_free(void *ws);
```

The differences with the other solvers are:

- Blocks are stored by columns, like a Fortran or LAPACK matrix. Entry `(i, j)` of an `n×p` block is at offset `i + j*n`. This applies to `B`, `X`, `X0`, and to the blocks `X` and `Y` of the callbacks.
- The callback receives the number of columns `p` and applies `A` to all of them in one call.
- `B` must have full column rank. The block methods orthonormalize the right-hand sides, so linearly dependent columns, such as a repeated right-hand side, cause a breakdown.
- The workspace option `memory` only applies to `block_gmres`. The solve options (`atol`, `rtol`, `itmax`, `verbose`, ...) work as for the other solvers.
- Both block solvers accept a preconditioner `matvec_M`, which is a left preconditioner for `block_gmres` and a centered one for `block_minres`. Only `block_gmres` uses a right preconditioner `matvec_N`, and `block_minres` ignores it.

The [C interface](@ref c-interface) and [Fortran interface](@ref fortran-interface) pages contain complete programs with block solvers.
See [Block Krylov methods](@ref block-krylov-methods) for the underlying algorithms.
