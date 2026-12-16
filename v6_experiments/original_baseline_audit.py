import sys
"""Read-only audit for spatial-heat-recovery: original problem + v6.1 vs v5.1 vs baselines."""
import importlib.util, inspect, json, time
from pathlib import Path
import numpy as np
from scipy import ndimage
from scipy.optimize import least_squares
from scipy.sparse import diags, eye
from scipy.sparse.linalg import splu, spsolve as sv

ar, as_, cl, zr, on, pi = np.arange, np.asarray, np.clip, np.zeros, np.ones, np.pi
sn, cs, nrm, pc = np.sin, np.cos, np.linalg.norm, time.perf_counter
_dg = lambda d, o=0: diags(d, o, format="csc")
_I = lambda n: eye(n, format="csc")

def _load(name, path):
  if not path.exists(): return None, f"missing:{path}"
  try:
    sp = importlib.util.spec_from_file_location(name, str(path))
    m = importlib.util.module_from_spec(sp); sys.modules[sp.name] = m; sp.loader.exec_module(m)
    return m, None
  except Exception as e: return None, f"{type(e).__name__}:{e}"

def _zbc(*a, **kw):
  return next((np.zeros_like(v, float) for v in (*a, *kw.values()) if isinstance(v, np.ndarray)), 0.)

def _arr(r, sh=None):
  if isinstance(r, dict): r = next((r[k] for k in ("a_rec","a_est","a_hat","a","u") if isinstance(r.get(k), np.ndarray)), r)
  elif isinstance(r, (tuple, list)):
    xs = [as_(x, float) for x in r if isinstance(x, np.ndarray)]
    r = next((a for a in xs if sh is None or a.shape == sh), xs[0] if xs else r)
  a = as_(r, float)
  if a.ndim == 0: raise ValueError(f"bad:{type(r).__name__}")
  return a

def _inv(mod, attr, amap, defs=None, sh=None):
  if not (mod and hasattr(mod, attr)): raise RuntimeError(f"{attr} missing")
  fn, kw, d = getattr(mod, attr), {}, defs or {}
  for k, p in inspect.signature(fn).parameters.items():
    if k in amap: kw[k] = amap[k]
    elif k in d and p.default is inspect.Parameter.empty: kw[k] = d[k]
  return _arr(fn(**kw), sh)

def _l2(est, ref):
  e, t = as_(est, float), as_(ref, float)
  if e.shape != t.shape:
    if e.ndim == 1: e = np.interp((ar(t.size)+.5)/t.size, (ar(e.size)+.5)/e.size, e)
    elif e.ndim == 2: e = ndimage.zoom(e, (t.shape[0]/e.shape[0], t.shape[1]/e.shape[1]), order=0)
    else: e = e.reshape(t.shape)
  return float(nrm(e-t)/max(float(nrm(t)), 1e-15))

def _noise(u, snr, seed):
  return u + np.random.default_rng(seed).normal(0., float(nrm(u))/np.sqrt(u.size)/10**(snr/20), u.shape)

def _neu_L(af, h):
  d = zr(af.size+1); d[:-1] += af; d[1:] += af
  return _dg([-af, d, -af], [-1, 0, 1])/(h*h)

def _heat_t008(af, u0, t=.08):
  n = u0.size; L, st, I = _neu_L(af, 1./n), max(40, n//2), _I(n)
  dt = t/st; lu, R, u = splu((I+.5*dt*L).tocsc()), (I-.5*dt*L).tocsc(), u0.copy()
  for _ in range(st): u = lu.solve(R@u)
  return float(np.mean(u[(ar(n)+.5)/n <= .25]))

def _orig_bench(snr=30., lam=12.5):
  by_n = {}
  for n in (64, 128, 256):
    h, I = 1./n, _I(n); x, xf = (ar(n)+.5)*h, ar(1, n)*h
    af = cl(1.+.65*sn(2*pi*xf)+.55*(xf>.5), .3, 3.)
    u0 = np.exp(-35.*(x-.65)**2); jt = _heat_t008(af, u0)
    wo = _noise(sv((lam*I+_neu_L(af, h)).tocsc(), u0), snr, 7)
    L1 = _neu_L(on(n-1), h); ws = sv((I+1e-6*(L1@L1)).tocsc(), wo)
    g, q, m = (ws[:-1]-ws[1:])/h, h*np.cumsum(u0-lam*ws)[:-1], n-1
    M = _dg(h*g*g) + 1e-5*(_neu_L(on(m-1), 1.)/h) + 1e-8*_I(m)
    jh = _heat_t008(cl(sv(M, h*g*q), .3, 3.), u0)
    by_n[str(n)] = {"j_true":jt, "j_hat":jh, "rel_err":float(abs(jh-jt)/max(abs(jt), 1e-15))}
  return {"shift_lambda":lam, "snr_db":snr, "baseline":"integrated_flux_h1_ls", "by_mesh":by_n}

def _f1_fb(a, f, ul=0., ur=0.):
  h = 1./a.size; h2 = h*h
  A = _neu_L(2*a[:-1]*a[1:]/np.maximum(a[:-1]+a[1:], 1e-12), h).tolil()
  A[0,0] += 2*a[0]/h2; A[-1,-1] += 2*a[-1]/h2
  rhs = np.array(f, float); rhs[0] += 2*a[0]*ul/h2; rhs[-1] += 2*a[-1]*ur/h2
  return sv(A.tocsc(), rhs)

def _sp2(d, rx, lx, ry, ly, w=None, h2=0.):
  if w is not None:
    d = d.copy(); d[:,0] += 2*w[:,0]/h2; d[:,-1] += 2*w[:,-1]/h2; d[0,:] += 2*w[0,:]/h2; d[-1,:] += 2*w[-1,:]/h2
  return _dg([d.ravel(), np.pad(rx,((0,0),(0,1))).ravel()[:-1], np.pad(lx,((0,0),(1,0))).ravel()[1:], ry.ravel(), ly.ravel()], [0,1,-1,d.shape[1],-d.shape[1]])

def _f2_fb(a, f):
  h2 = 1./a.shape[0]**2
  cx = 2*a[:,:-1]*a[:,1:]/np.maximum(a[:,:-1]+a[:,1:], 1e-12)/h2
  cy = 2*a[:-1,:]*a[1:,:]/np.maximum(a[:-1,:]+a[1:,:], 1e-12)/h2
  d = np.zeros_like(a); d[:,:-1] += cx; d[:,1:] += cx; d[:-1,:] += cy; d[1:,:] += cy
  return sv(_sp2(d, -cx, -cx, -cy, -cy, a, h2), f.ravel()).reshape(a.shape)

def _b1(uo, f, fwd):
  w = float(np.sqrt(5e-3*max(float(nrm(uo)), 1e-12)**2))
  return cl(least_squares(lambda a: np.concatenate([_arr(fwd(a,f,0.,0.), uo.shape)-uo, w*np.diff(a)]), np.full(uo.size, 1.65), bounds=(.3,3.), method="trf", ftol=1e-6, xtol=1e-6, max_nfev=25).x, .3, 3.)

def _b2(uo, fg):
  ny, nx = uo.shape; h2, n = 1./nx**2, ny*nx
  ex, ey = on((ny, nx-1))/h2, on((ny-1, nx))/h2
  dl = zr((ny, nx)); dl[:,:-1] += ex; dl[:,1:] += ex; dl[:-1,:] += ey; dl[1:,:] += ey
  Ln, Ld, I = _sp2(dl,-ex,-ex,-ey,-ey), _sp2(dl,-ex,-ex,-ey,-ey, on((ny,nx)), h2), _I(n)
  us = sv((I+1e-5*(Ld@Ld)).tocsc(), uo.ravel()).reshape(ny, nx)
  dux, duy = (us[:,:-1]-us[:,1:])/(2*h2), (us[:-1,:]-us[1:,:])/(2*h2)
  db = zr((ny, nx)); db[:,:-1] += dux; db[:,1:] -= dux; db[:-1,:] += duy; db[1:,:] -= duy
  B, fv = _sp2(db, dux, -dux, duy, -duy, us, h2), fg.ravel()
  sc = max(float(np.mean(np.abs(fv)))/10., 1e-6)**2
  return cl(sv(((B.T@B)+sc*Ln+1e-6*I).tocsc(), B.T@fv).reshape(ny, nx), .3, 3.)

def _timed(fn, at):
  t0 = pc()
  try:
    a, dt = fn(), float(pc()-t0); ok = bool(np.all(np.isfinite(a)))
    return {"ok":ok, "rel_l2":_l2(a,at) if ok else None, "elapsed_s":dt, "error":None if ok else "non-finite"}
  except Exception as e: return {"ok":False, "rel_l2":None, "elapsed_s":float(pc()-t0), "error":f"{type(e).__name__}:{e}"}

def _v5_1d(v5, u, f):
  ui, fi, rs = u, f, False
  if v5 and hasattr(v5, "build_1d_stiffness"):
    try:
      kn = int(v5.build_1d_stiffness(on(u.size)).shape[0])
      if 0 < kn != u.size:
        xs, xd = (ar(u.size)+.5)/u.size, np.linspace(1/(kn+1), kn/(kn+1), kn)
        ui, fi, rs = np.interp(xd, xs, u), np.interp(xd, xs, f), True
    except Exception: pass
  d = {"reg_lam":1e-3, "lam":1e-3, "a_min":.3, "a_max":3., "max_iter":80}
  try: return _inv(v5, "recover_1d_adjoint_ols_v51", {"u_obs":ui,"u":ui,"f_vec":fi,"f":fi}, d, u.shape)
  except Exception:
    if not rs: raise
    return _inv(v5, "recover_1d_adjoint_ols_v51", {"u_obs":u,"u":u,"f_vec":f,"f":f}, d, u.shape)

def _chk(n, c, t, a, ok, d):
  return {"name":n, "category":c, "threshold":t, "actual":a, "passed":bool(ok), "detail":d}

def _neu_solve_jac(af, u0, lam=12.5):
  from scipy.linalg import cholesky_banded, cho_solve_banded
  n = u0.size; h = 1.0 / n; inv_h2 = 1.0 / (h * h)
  t = af * inv_h2
  diag = np.full(n, lam, dtype=np.float64)
  diag[:-1] += t; diag[1:] += t
  ab = np.zeros((2, n), dtype=np.float64)
  ab[0, 1:] = -t; ab[1, :] = diag
  cb = cholesky_banded(ab, lower=False)
  w = cho_solve_banded((cb, False), u0)
  dw = (w[:-1] - w[1:]) * inv_h2
  G = np.zeros((n, n - 1), dtype=np.float64)
  idx = ar(n - 1)
  G[idx, idx] = -dw; G[idx + 1, idx] = dw
  return w, cho_solve_banded((cb, False), G)

def _heat_resp_l2(af, u0, t=0.08):
  n = u0.size; h = 1.0 / n
  L, st, I = _neu_L(af, h), max(40, n // 2), _I(n)
  dt = t / st; lu, R, u = splu((I + 0.5 * dt * L).tocsc()), (I - 0.5 * dt * L).tocsc(), u0.copy()
  for _ in range(st): u = lu.solve(R @ u)
  return float(h * np.dot(u0, u))

def _orig_flux(u0, wo, lam=12.5):
  n = u0.size; h = 1.0 / n
  q = h * np.cumsum(u0 - lam * wo)[:-1]
  g = (wo[:-1] - wo[1:]) / h
  return cl(np.divide(q, g, out=np.full_like(q, 0.3), where=np.abs(g) > 1e-12), 0.3, 3.0)

def _h1_flux(u0, wo, lam=12.5):
  n = u0.size; h = 1.0 / n; I = _I(n)
  L1 = _neu_L(on(n - 1), h)
  ws = sv((I + 1e-6 * (L1 @ L1)).tocsc(), wo)
  g, q, m = (ws[:-1] - ws[1:]) / h, h * np.cumsum(u0 - lam * ws)[:-1], n - 1
  M = _dg(h * g * g) + 1e-5 * (_neu_L(on(m - 1), 1.0) / h) + 1e-8 * _I(m)
  return cl(sv(M, h * g * q), 0.3, 3.0)

def _h1_neumann_ols(u0, wo, lam=12.5):
  n = u0.size; m = n - 1
  reg_w = float(np.sqrt(2e-4 * np.dot(wo, wo)))
  D = zr((m - 1, m)); idx = ar(m - 1); D[idx, idx] = -reg_w; D[idx, idx + 1] = reg_w
  def res(af):
    w, _ = _neu_solve_jac(af, u0, lam)
    return np.concatenate([w - wo, reg_w * np.diff(af)])
  def jac(af):
    _, J = _neu_solve_jac(af, u0, lam)
    return np.vstack([J, D])
  r = least_squares(res, np.full(m, 1.5), jac=jac, bounds=(0.3, 3.0), method="trf", ftol=1e-6, xtol=1e-6, max_nfev=25)
  return cl(r.x, 0.3, 3.0)

def _audit_neumann_and_refined(v6, v5):
  lam = 12.5
  neu_out, chks = {"protocol": "4x_fine_to_coarse_neumann_t0.08_left_quarter", "cases": {}}, []
  for kind in ("smooth_jump", "step_barrier"):
    af_fn = (lambda x: cl(1.0 + 0.65 * sn(2 * pi * x) + 0.55 * (x > 0.5), 0.3, 3.0)) if kind == "smooth_jump" else (lambda x: np.where((x >= 0.25) & (x <= 0.60), 2.4, 0.8))
    neu_out["cases"][kind] = {}
    for n in (64, 128):
      nf = 4 * n
      af_fine = af_fn(ar(1, nf) / nf)
      u0_fine = np.where((ar(nf) + 0.5) / nf <= 0.25, 2.0, 0.0)
      j_true = _heat_resp_l2(af_fine, u0_fine, 0.08)
      w_fine, _ = _neu_solve_jac(af_fine, u0_fine, lam)
      w_clean = w_fine.reshape(n, 4).mean(axis=1)
      u0_c = np.where((ar(n) + 0.5) / n <= 0.25, 2.0, 0.0)
      af_true = af_fn(ar(1, n) / n)
      xc = (ar(n) + 0.5) / n
      neu_out["cases"][kind][str(n)] = {"j_true_4x_fine": j_true, "by_snr": {}}
      for snr in (30.0, 20.0):
        rec = {m: {"j_rel": [], "a_rel": [], "ms": []} for m in ("orig_flux", "h1_flux", "h1_neumann_ols", "v6_adapted", "v5_adapted")}
        for sd in (7, 17, 27):
          wo = _noise(w_clean, snr, sd)
          f_eff = u0_c - lam * wo
          ramp = wo[0] * (1.0 - xc) + wo[-1] * xc
          runners = [
            ("orig_flux", lambda: _orig_flux(u0_c, wo, lam)),
            ("h1_flux", lambda: _h1_flux(u0_c, wo, lam)),
            ("h1_neumann_ols", lambda: _h1_neumann_ols(u0_c, wo, lam)),
          ]
          if v6 and hasattr(v6, "solve_1d_adjoint_bregman_tv"):
            runners.append(("v6_adapted", lambda: (lambda a: 0.5 * (a[:-1] + a[1:]))(v6.solve_1d_adjoint_bregman_tv(wo, f_eff, u_left=float(wo[0]), u_right=float(wo[-1]), a_min=0.3, a_max=3.0)[0])))
          if v5 and hasattr(v5, "recover_1d_adjoint_ols_v51"):
            runners.append(("v5_adapted", lambda: (lambda a: 0.5 * (a[:-1] + a[1:]))(v5.recover_1d_adjoint_ols_v51(wo - ramp, f_eff, reg_lam=1e-3, a_min=0.3, a_max=3.0, max_iter=25)[0])))
          for mname, fn in runners:
            ts = pc()
            af_e = fn()
            ms = (pc() - ts) * 1e3
            jh = _heat_resp_l2(af_e, u0_c, 0.08)
            rec[mname]["j_rel"].append(float(abs(jh - j_true) / max(abs(j_true), 1e-15)))
            rec[mname]["a_rel"].append(_l2(af_e, af_true))
            rec[mname]["ms"].append(float(ms))
        summary = {}
        for mname, d in rec.items():
          if d["j_rel"]:
            summary[mname] = {
              "mean_j_rel": float(np.mean(d["j_rel"])), "max_j_rel": float(np.max(d["j_rel"])),
              "mean_a_rel": float(np.mean(d["a_rel"])), "mean_ms": float(np.mean(d["ms"])),
            }
        neu_out["cases"][kind][str(n)]["by_snr"][f"{int(snr)}dB"] = summary

  # Refined-mesh (2x fine -> coarse) elliptic comparison with identical noise & consistent [0.3, 3.0] box
  ell_out = {"1d_2x_fine_64_20db": {}, "2d_2x_fine_24x24_20db": {}}
  if v6 and hasattr(v6, "forward_1d_fvm") and hasattr(v6, "solve_1d_adjoint_bregman_tv"):
    nc, nf = 64, 128
    xf, xc = (ar(nf) + 0.5) / nf, (ar(nc) + 0.5) / nc
    f_f, f_c = np.full(nf, 10.0), np.full(nc, 10.0)
    for cn, afn in (("smooth", lambda x: cl(1.2 + 0.6 * sn(2 * pi * x) + 0.25 * cs(4 * pi * x), 0.3, 3.0)),
                    ("step", lambda x: np.where((x >= 0.25) & (x <= 0.60), 2.4, 0.8))):
      uf = v6.forward_1d_fvm(afn(xf), f_f, 0.0, 0.0)
      uc, ac = 0.5 * (uf[0::2] + uf[1::2]), afn(xc)
      rs = {"v6.1": [], "v5.1": [], "h1_trf": []}
      for sd in (0, 1, 2):
        uo = _noise(uc, 20.0, sd)
        rs["v6.1"].append(_timed(lambda u=uo: v6.solve_1d_adjoint_bregman_tv(u, f_c, 0.0, 0.0, a_min=0.3, a_max=3.0)[0], ac))
        rs["v5.1"].append(_timed(lambda u=uo: v5.recover_1d_adjoint_ols_v51(u, f_c, reg_lam=1e-3, a_min=0.3, a_max=3.0, max_iter=40)[0], ac))
        rs["h1_trf"].append(_timed(lambda u=uo: _b1(u, f_c, v6.forward_1d_fvm), ac))
      ell_out["1d_2x_fine_64_20db"][cn] = {m: {"mean_rel_l2": float(np.mean([r["rel_l2"] for r in ls if r["ok"]])), "mean_ms": float(np.mean([r["elapsed_s"] * 1e3 for r in ls]))} for m, ls in rs.items()}

  if v6 and hasattr(v6, "forward_2d_fvm") and hasattr(v6, "solve_2d_weak_p0_tv_admm"):
    ny, nx = 24, 24
    xc, yc = (ar(nx) + 0.5) / nx, (ar(ny) + 0.5) / ny; X, Y = np.meshgrid(xc, yc)
    xf, yf = (ar(2 * nx) + 0.5) / (2 * nx), (ar(2 * ny) + 0.5) / (2 * ny); Xf, Yf = np.meshgrid(xf, yf)
    f_c, f_f = 100.0 * sn(4 * pi * X) * sn(4 * pi * Y), 100.0 * sn(4 * pi * Xf) * sn(4 * pi * Yf)
    for cn, afn in (("smooth", lambda Xg, Yg: cl(1.3 + 0.5 * sn(pi * Xg) * sn(pi * Yg) + 0.3 * cs(2 * pi * Xg), 0.3, 3.0)),
                    ("circle", lambda Xg, Yg: np.where((Xg - 0.5) ** 2 + (Yg - 0.5) ** 2 <= 0.25 ** 2, 1.0, 2.0))):
      uf = v6.forward_2d_fvm(afn(Xf, Yf), f_f, _zbc)
      uc = 0.25 * (uf[0::2, 0::2] + uf[1::2, 0::2] + uf[0::2, 1::2] + uf[1::2, 1::2])
      ac = afn(X, Y); uo = _noise(uc, 20.0, 11)
      ell_out["2d_2x_fine_24x24_20db"][cn] = {
        "v6.1": _timed(lambda u=uo: v6.solve_2d_weak_p0_tv_admm(u, f_c, _zbc, radii_cells=(2, 3), a_min=0.3, a_max=3.0, ols_steps=5)[0], ac),
        "v5.1": _timed(lambda u=uo: v5.recover_2d_petrov_galerkin_v51(u, f_c, n_coarse_param=8, n_test_1d=12, reg_lambda=1e-2, a_min=0.3), ac),
        "fd_h1": _timed(lambda u=uo: _b2(u, f_c), ac),
      }

  # Audit checks on refined-grid Neumann heat recovery & refined-grid elliptic comparison
  for kind in ("smooth_jump", "step_barrier"):
    s128_30 = neu_out["cases"][kind]["128"]["by_snr"]["30dB"]
    s128_20 = neu_out["cases"][kind]["128"]["by_snr"]["20dB"]
    e6_30, eh_30, e5_30 = s128_30["v6_adapted"]["mean_j_rel"], s128_30["h1_neumann_ols"]["mean_j_rel"], s128_30["v5_adapted"]["mean_j_rel"]
    e6_20, eh_20 = s128_20["v6_adapted"]["mean_j_rel"], s128_20["h1_neumann_ols"]["mean_j_rel"]
    chks.append(_chk(f"neumann_4xfine_{kind}_n128_30db_vs_h1", "neumann_refined", f"v6<={eh_30:.4g}", e6_30, e6_30 <= eh_30, f"v6_adp={e6_30:.3e} vs h1_ols={eh_30:.3e}, v5_adp={e5_30:.3e}"))
    chks.append(_chk(f"neumann_4xfine_{kind}_n128_20db_vs_h1", "neumann_refined", f"v6<={eh_20:.4g}", e6_20, e6_20 <= eh_20, f"v6_adp={e6_20:.3e} vs h1_ols={eh_20:.3e}"))
  e1_sm = ell_out["1d_2x_fine_64_20db"]["smooth"]
  e2_ci = ell_out["2d_2x_fine_24x24_20db"]["circle"]
  chks.append(_chk("elliptic_2xfine_1d_smooth_vs_h1", "elliptic_refined", f"v6<={e1_sm['h1_trf']['mean_rel_l2']:.4g}", e1_sm["v6.1"]["mean_rel_l2"], e1_sm["v6.1"]["mean_rel_l2"] <= e1_sm["h1_trf"]["mean_rel_l2"], f"v6={e1_sm['v6.1']['mean_rel_l2']:.4f}, v5={e1_sm['v5.1']['mean_rel_l2']:.4f}, h1={e1_sm['h1_trf']['mean_rel_l2']:.4f}"))
  chks.append(_chk("elliptic_2xfine_2d_circle_vs_v5_h1", "elliptic_refined", "v6<=min(v5,h1)", e2_ci["v6.1"]["rel_l2"], e2_ci["v6.1"]["rel_l2"] <= min(e2_ci["v5.1"]["rel_l2"], e2_ci["fd_h1"]["rel_l2"]), f"v6={e2_ci['v6.1']['rel_l2']:.4f}, v5={e2_ci['v5.1']['rel_l2']:.4f}, fd_h1={e2_ci['fd_h1']['rel_l2']:.4f}"))

  return {"neumann_4x_fine_recheck": neu_out, "elliptic_2x_fine_recheck": ell_out}, chks

def run_audit() -> dict:
  t0, P = pc(), Path(__file__).resolve().parent
  v6, v6e = _load("shr_v6", P/"improved_algo.py")
  v5, v5e = _load("shr_v5", P.parent/"v5_experiments"/"improved_algo.py")
  al = bool(v6 and any(any(k in f"{n}{inspect.signature(fn)}".lower() for k in ("neumann","t_end","heat_response","sensor")) for n, fn in inspect.getmembers(v6, inspect.isfunction)))
  orig = _orig_bench()
  f1s = (lambda a,f,ul=0.,ur=0.: _inv(v6,"forward_1d_fvm",{"a":a,"f":f,"u_left":ul,"u_right":ur},sh=a.shape)) if (v6 and hasattr(v6,"forward_1d_fvm")) else _f1_fb
  x1, f1, c1, d16 = (ar(64)+.5)/64., np.full(64,10.), {}, {"u_left":0.,"u_right":0.,"a_min":.3,"a_max":3.}
  for cn, at in (("smooth", cl(1.2+.6*sn(2*pi*x1)+.25*cs(4*pi*x1),.3,3.)), ("step", np.where((x1>=.25)&(x1<=.60),2.4,.8))):
    uc, rs = f1s(at,f1,0.,0.), {"v6.1":[],"v5.1":[],"h1_trf":[]}
    for s in (0,1,2):
      uo = _noise(uc, 20., s)
      rs["v6.1"].append(_timed(lambda u=uo: _inv(v6,"solve_1d_adjoint_bregman_tv",{"u_obs":u,"u":u,"f":f1,"f_vec":f1},d16,u.shape), at))
      rs["v5.1"].append(_timed(lambda u=uo: _v5_1d(v5,u,f1), at))
      rs["h1_trf"].append(_timed(lambda u=uo: _b1(u,f1,f1s), at))
    c1[cn] = {m:{"mean_rel_l2":float(np.mean([r["rel_l2"] for r in ls if r["ok"]])) if any(r["ok"] for r in ls) else None, "elapsed_s":float(sum(r["elapsed_s"] for r in ls)), "per_seed":ls} for m,ls in rs.items()}

  f2s = (lambda a,f: _inv(v6,"forward_2d_fvm",{"a":a,"f":f,"bc_func":_zbc},sh=a.shape)) if (v6 and hasattr(v6,"forward_2d_fvm")) else _f2_fb
  g = (ar(32)+.5)/32.; xx, yy = np.meshgrid(g, g)
  f2, c2, d26, d25 = np.full((32,32),10.), {}, {"bc_func":_zbc,"a_min":.3,"a_max":3.}, {"n_coarse_param":8,"n_test_1d":12,"reg_lambda":1e-2,"a_min":.3}
  for cn, at in (("smooth", cl(1.3+.5*sn(pi*xx)*sn(pi*yy)+.3*cs(2*pi*xx),.3,3.)), ("inclusion", np.where((xx-.38)**2+(yy-.42)**2<=.20**2,2.4,.8))):
    try: uc = f2s(at, f2)
    except Exception: uc = _f2_fb(at, f2)
    uo = _noise(uc, 20., 42)
    c2[cn] = {"v6.1":_timed(lambda u=uo: _inv(v6,"solve_2d_weak_p0_tv_admm",{"u_obs":u,"u":u,"f":f2,"f_grid":f2},d26,u.shape), at), "v5.1":_timed(lambda u=uo: _inv(v5,"recover_2d_petrov_galerkin_v51",{"u_obs":u,"u":u,"f_grid":f2,"f":f2},d25,u.shape), at), "fd_h1":_timed(lambda u=uo: _b2(u,f2), at)}

  recheck, c_extra = _audit_neumann_and_refined(v6, v5)
  dt, mx = float(pc()-t0), max(v["rel_err"] for v in orig["by_mesh"].values())
  chk = [_chk("original_problem_alignment","original","Neumann t=0.08","aligned" if al else "dirichlet_only",al,"v5.1/v6.1 drifted to Dirichlet elliptic inversion."), _chk("original_baseline_mesh_stable","original","rel_err<=0.05",round(mx,6),mx<=.05,str({k:round(v["rel_err"],4) for k,v in orig["by_mesh"].items()}))]
  for dm, dtbl, bk, bnds in (("1d",c1,"h1_trf",(("smooth",.15),("step",.20))), ("2d",c2,"fd_h1",(("smooth",.20),("inclusion",.25)))):
    ek = "mean_rel_l2" if dm=="1d" else "rel_l2"
    for cn, b in bnds:
      e6, e5, eb = dtbl[cn]["v6.1"][ek], dtbl[cn]["v5.1"][ek], dtbl[cn][bk][ek]
      chk += [_chk(f"{dm}_{cn}_bound",dm,f"<={b}",e6,e6 is not None and e6<=b,f"v6={e6},v5={e5},{bk}={eb}"), _chk(f"{dm}_{cn}_vs_v5",dm,"v6<=v5",[e6,e5],e6 is not None and e5 is not None and e6<=e5,f"{e6} vs {e5}"), _chk(f"{dm}_{cn}_vs_base",dm,f"v6<={bk}",[e6,eb],e6 is not None and eb is not None and e6<=eb,f"{e6} vs {eb}")]
  chk += c_extra
  chk.append(_chk("runtime_budget","runtime","<10s",round(dt,4),dt<10.,f"{dt:.3f}s"))
  return {"repo":"spatial-heat-recovery", "original_problem_alignment":{"aligned":al,"v6_err":v6e,"v5_err":v5e}, "comparisons":{"original_1d_neumann":orig,"1d_20db":c1,"2d_32x32_20db":c2,"neumann_4x_fine_recheck":recheck["neumann_4x_fine_recheck"],"elliptic_2x_fine_recheck":recheck["elliptic_2x_fine_recheck"]}, "checks":chk, "summary":{"passed":sum(c["passed"] for c in chk),"total":len(chk),"failed":[c["name"] for c in chk if not c["passed"]]}, "elapsed_s":dt}

if __name__ == "__main__":
  print(json.dumps(run_audit(), indent=2, ensure_ascii=False))
