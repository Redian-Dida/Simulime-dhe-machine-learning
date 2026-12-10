# Skripti per detyrat ne simulime dhe metoda numerike si dhe machine learning
# Punoi Redian Dida

import os
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import brentq
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.linear_model import LinearRegression, Ridge, Lasso, LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import GroupKFold, KFold, StratifiedGroupKFold, cross_val_score, cross_val_predict
from sklearn.metrics import average_precision_score, confusion_matrix, precision_score, recall_score, balanced_accuracy_score

SEED = 42
np.random.seed(SEED)
os.makedirs("rezultate", exist_ok=True)


def integrali_trapez(y_vlerat, x_vlerat):
    shuma = 0.0
    for i in range(len(x_vlerat) - 1):
        shuma += 0.5 * (y_vlerat[i] + y_vlerat[i + 1]) * (x_vlerat[i + 1] - x_vlerat[i])
    return shuma


def llogarit_rendin(gabimet):
    rendet = [np.nan]
    for i in range(1, len(gabimet)):
        if gabimet[i - 1] > 0 and gabimet[i] > 0:
            rendet.append(np.log2(gabimet[i - 1] / gabimet[i]))
        else:
            rendet.append(np.nan)
    return rendet


def interpolim_linear(x_pikat, y_pikat, x_pyetje):
    # E shkrova vete interpolimin me segmente qe te mos varem nga funksione te gatshme.
    if np.ndim(x_pyetje) == 0:
        x_val = float(x_pyetje)
        if x_val <= x_pikat[0]:
            return y_pikat[0]
        if x_val >= x_pikat[-1]:
            return y_pikat[-1]
        for i in range(len(x_pikat) - 1):
            if x_pikat[i] <= x_val <= x_pikat[i + 1]:
                pjerrsia = (y_pikat[i + 1] - y_pikat[i]) / (x_pikat[i + 1] - x_pikat[i])
                return y_pikat[i] + pjerrsia * (x_val - x_pikat[i])
    return np.array([interpolim_linear(x_pikat, y_pikat, xv) for xv in x_pyetje])


def metoda_biseksionit(funks, a, b, tol=1e-6, max_hapa=100):
    fa = funks(a)
    funks(b)
    thirrje = 2
    for hapi in range(1, max_hapa + 1):
        mesi = 0.5 * (a + b)
        fm = funks(mesi)
        thirrje += 1
        if abs(fm) < tol or 0.5 * (b - a) < tol:
            return mesi, hapi, thirrje
        if fa * fm <= 0:
            b = mesi
        else:
            a = mesi
            fa = fm
    return 0.5 * (a + b), max_hapa, thirrje


def metoda_njutonit(funks, dfunks, x_fillim, tol=1e-6, max_hapa=50):
    x_c = float(x_fillim)
    thirrje = 0
    for hapi in range(1, max_hapa + 1):
        fx = funks(x_c)
        dfx = dfunks(x_c)
        thirrje += 2
        if abs(fx) < tol or dfx == 0:
            return x_c, hapi, thirrje
        x_tjeter = x_c - fx / dfx
        if abs(x_tjeter - x_c) < tol:
            return x_tjeter, hapi, thirrje
        x_c = x_tjeter
    return x_c, max_hapa, thirrje

# Detyra 1  Kalibrimi i nje sonde rezistive  

def detyra_1():
    # Marr te dhenat e kalibrimit dhe te kontrollit nga skedari.
    df = pd.read_csv("kalibrim.csv")
    df_kal = df[df["roli"] == "kalibrim"].sort_values("x")
    df_kon = df[df["roli"] == "kontroll"].sort_values("x")
    xk, yk = df_kal["x"].values, df_kal["y"].values
    xkon, ykon = df_kon["x"].values, df_kon["y"].values
    x_rrjete = np.linspace(0, 180, 400)

    def parashiko_model(shkalla, x_tr, y_tr, x_te):
        if shkalla is None:
            return interpolim_linear(x_tr, y_tr, x_te)
        return np.polyval(np.polyfit(x_tr, y_tr, shkalla), x_te)

    tabela_1 = []
    for emri, shkalla in [("PWL", None), ("Poly1", 1), ("Poly3", 3), ("Poly6", 6)]:
        gabime_cv = []
        for pjese in np.array_split(np.arange(1, len(xk) - 1), 4):
            maska = np.ones(len(xk), dtype=bool)
            maska[pjese] = False
            maska[0] = maska[-1] = True
            y_cv_pred = parashiko_model(shkalla, xk[maska], yk[maska], xk[pjese])
            gabime_cv.extend(yk[pjese] - y_cv_pred)

        gabime_cv = np.array(gabime_cv)
        y_g = parashiko_model(shkalla, xk, yk, x_rrjete)
        y_k_pred = parashiko_model(shkalla, xk, yk, xkon)
        gab_kon = ykon - y_k_pred

        tabela_1.append({
            "Modeli": emri, "CV_RMSE": np.sqrt(np.mean(gabime_cv ** 2)),
            "CV_MaxAE": np.max(np.abs(gabime_cv)), "Monotone": np.all(np.diff(y_g) > 0),
            "Kon_RMSE": np.sqrt(np.mean(gab_kon ** 2)), "Kon_MaxAE": np.max(np.abs(gab_kon)),
        })
    pd.DataFrame(tabela_1).to_csv("rezultate/detyra_1_tabela.csv", index=False)

    # Kontrolloj kushtezimin e Vandermonde ne float32 dhe float64.
    tabela_v = []
    for emri_tip, tip_np in [("float32", np.float32), ("float64", np.float64)]:
        x_t, y_t = xk.astype(tip_np), yk.astype(tip_np)
        x_norm = (tip_np(2) * x_t / tip_np(180) - tip_np(1)).astype(tip_np)
        for emri_var, vec_x in [("x", x_t), ("2x/xmax-1", x_norm)]:
            V = np.vander(vec_x, 7, increasing=True)
            koef = np.linalg.lstsq(V, y_t, rcond=None)[0]
            y_hat = (V @ koef).astype(np.float64)
            tabela_v.append({
                "Tipi": emri_tip, "Variabla": emri_var,
                "Cond2": np.linalg.cond(V.astype(np.float64), 2),
                "Mbetja": np.linalg.norm(y_hat - y_t.astype(np.float64)),
            })
    pd.DataFrame(tabela_v).to_csv("rezultate/detyra_1_vandermonde.csv", index=False)

    ys, dy, xlim = 43.6067, 0.874, 111.6
    p3 = np.polyfit(xk, yk, 3)
    dp3, ip3 = np.polyder(p3), np.polyint(p3)

    # Gjej rrenjet per pragun dhe kufijte e tij me metodat e kerkuara.
    rrenjet = []
    for y_vlera in [ys - dy, ys, ys + dy]:
        r_brent = brentq(lambda z: np.polyval(p3, z) - y_vlera, 0, 180)
        r_p3_bis, h_p3, th_p3 = metoda_biseksionit(lambda z: np.polyval(p3, z) - y_vlera, 0, 180)
        r_pwl_bis, h_pwl, th_pwl = metoda_biseksionit(lambda z: interpolim_linear(xk, yk, z) - y_vlera, 0, 180)
        rrenjet.append({
            "y_vlera": y_vlera, "p3_brent": r_brent, "p3_bis": r_p3_bis,
            "p3_bis_hapa": h_p3, "p3_bis_f": th_p3, "pwl_bis": r_pwl_bis,
            "pwl_bis_hapa": h_pwl, "pwl_bis_f": th_pwl,
        })
    for x_nisje in [50.0, 150.0]:
        r_nj, h_nj, th_nj = metoda_njutonit(lambda z: np.polyval(p3, z) - ys, lambda z: np.polyval(dp3, z), x_nisje)
        rrenjet.append({"y_vlera": ys, "nisje_njuton": x_nisje, "njuton_x": r_nj, "njuton_hapa": h_nj, "njuton_f": th_nj})
    pd.DataFrame(rrenjet).to_csv("rezultate/detyra_1_rrenjet.csv", index=False)

    d_ekzakt = np.polyval(dp3, xlim)
    m_ekzakt = (np.polyval(ip3, 180) - np.polyval(ip3, 0)) / 180.0

    tab_der = []
    for h in [0.8, 0.4, 0.2, 0.1, 0.05, 0.025]:
        df_h = (np.polyval(p3, xlim + h) - np.polyval(p3, xlim - h)) / (2.0 * h)
        tab_der.append({"h": h, "df_num": df_h, "Gabimi": abs(df_h - d_ekzakt)})
    pd.DataFrame(tab_der).to_csv("rezultate/detyra_1_derivata.csv", index=False)

    tab_int = []
    for N in [4, 10, 20, 80]:
        xn = np.linspace(0, 180, N + 1)
        hn = 180.0 / N
        yn = np.polyval(p3, xn)
        tr = integrali_trapez(yn, xn) / 180.0
        sp = (hn / 3.0) * (yn[0] + yn[-1] + 4.0 * np.sum(yn[1:-1:2]) + 2.0 * np.sum(yn[2:-1:2])) / 180.0
        tab_int.append({"N": N, "Trapez": tr, "Gab_T": abs(tr - m_ekzakt), "Simpson": sp, "Gab_S": abs(sp - m_ekzakt)})
    pd.DataFrame(tab_int).to_csv("rezultate/detyra_1_integrali.csv", index=False)

    nen_pikat = sorted(set([0, len(xk) - 1] + list(range(1, len(xk) - 1))[::2]))
    p3_nen = np.polyfit(xk[nen_pikat], yk[nen_pikat], 3)
    brentq(lambda z: np.polyval(p3_nen, z) - ys, 0, 180)

    plt.figure()
    plt.plot(xk, yk, "o", label="Kalibrim")
    plt.plot(xkon, ykon, "s", label="Kontroll")
    plt.plot(x_rrjete, np.polyval(p3, x_rrjete), label="Poly3")
    plt.plot(x_rrjete, interpolim_linear(xk, yk, x_rrjete), "--", label="PWL")
    plt.axvline(xlim, color="r", linestyle="--", label="x_lim")
    plt.ylabel("y [Ω]")
    plt.xlabel("x [°C]")
    plt.legend()
    plt.savefig("rezultate/detyra_1_figura.png")
    plt.close()

# Detyra 2  Teli i tendosur i nje demonstruesi per superpozimin e valeve 
 
def detyra_2():
    L, c, A, a, b, m = 1.45, 38.0, 1.7, -0.25, -0.24, 3
    xs, T = 0.53 * L, 2.0 * L / c
    w1, wm = np.pi * c / L, 3.0 * np.pi * c / L
    s1, sm = np.sin(np.pi * xs / L), np.sin(m * np.pi * xs / L)

    def ana_e_djathte(gj):
        return np.array([gj[1], -(w1 ** 2) * gj[0], gj[3], -(wm ** 2) * gj[2]], dtype=float)

    def zgjidhja_eksakte(xv, tv, shpejtesia=c):
        p1 = A * np.cos(np.pi * shpejtesia / L * tv) * np.sin(np.pi * xv / L)
        pm = (a * A * np.cos(m * np.pi * shpejtesia / L * tv) + (b * A / (m * np.pi)) * np.sin(m * np.pi * shpejtesia / L * tv)) * np.sin(m * np.pi * xv / L)
        return p1 + pm

    def gjej_kohen_kalimit(tv, uv, pragu):
        for i in range(len(uv) - 1):
            if uv[i] >= pragu and uv[i + 1] < pragu:
                return tv[i] + ((pragu - uv[i]) / (uv[i + 1] - uv[i])) * (tv[i + 1] - tv[i])

    def gjej_kohen_ref(shpejtesia, pragu):
        t_rr = np.linspace(0, 2.0 * L / shpejtesia, 4001)
        u_rr = zgjidhja_eksakte(xs, t_rr, shpejtesia)
        for i in range(len(u_rr) - 1):
            if u_rr[i] >= pragu and u_rr[i + 1] < pragu:
                return brentq(lambda t: zgjidhja_eksakte(xs, t, shpejtesia) - pragu, t_rr[i], t_rr[i + 1], xtol=1e-10)

    u_prag = 0.58 * zgjidhja_eksakte(xs, 0.0)
    t_ref = gjej_kohen_ref(c, u_prag)

    # Krahasoj Euler-in dhe RK4-ne per hapa te ndryshem kohore.
    tab_modale = []
    for h_synim in [T / 200, T / 400, T / 800, T / 1600]:
        nh = int(round(T / h_synim))
        h = T / nh
        th = np.arange(nh + 1) * h
        gj_e = np.array([A, 0.0, a * A, b * A * c / L], dtype=float)
        gj_r = gj_e.copy()
        u_e, u_r = [gj_e[0] * s1 + gj_e[2] * sm], [gj_r[0] * s1 + gj_r[2] * sm]

        for _ in range(nh):
            gj_e = gj_e + h * ana_e_djathte(gj_e)
            k1 = ana_e_djathte(gj_r)
            k2 = ana_e_djathte(gj_r + 0.5 * h * k1)
            k3 = ana_e_djathte(gj_r + 0.5 * h * k2)
            k4 = ana_e_djathte(gj_r + h * k3)
            gj_r = gj_r + (h / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
            u_e.append(gj_e[0] * s1 + gj_e[2] * sm)
            u_r.append(gj_r[0] * s1 + gj_r[2] * sm)

        u_ex = zgjidhja_eksakte(xs, th)
        tab_modale.append({
            "dt": h, "Euler_du": np.max(np.abs(np.array(u_e) - u_ex)),
            "Euler_dt": abs(gjej_kohen_kalimit(th, u_e, u_prag) - t_ref), "Euler_ev": nh,
            "RK4_du": np.max(np.abs(np.array(u_r) - u_ex)),
            "RK4_dt": abs(gjej_kohen_kalimit(th, u_r, u_prag) - t_ref), "RK4_ev": 4 * nh,
        })

    df_mod = pd.DataFrame(tab_modale)
    df_mod["Euler_rendi"] = llogarit_rendin(df_mod["Euler_du"])
    df_mod["RK4_rendi"] = llogarit_rendin(df_mod["RK4_du"])
    df_mod.to_csv("rezultate/detyra_2_modale.csv", index=False)

    def simulim_fdm(nr_pike, cfl_nr, shpejtesia=c, zhurme=0.0):
        dt = cfl_nr * (L / nr_pike) / shpejtesia
        nt = int(np.floor((2.0 * L / shpejtesia) / dt + 1e-12))
        x_rr = np.linspace(0, L, nr_pike + 1)
        t_rr = np.arange(nt + 1) * dt
        u = np.zeros((nt + 1, nr_pike + 1))

        u[0] = zgjidhja_eksakte(x_rr, 0.0, shpejtesia)
        if zhurme != 0.0:
            u[0] += zhurme * A * np.sin((nr_pike - 1) * np.pi * np.arange(nr_pike + 1) / nr_pike)
        u[0, 0] = u[0, -1] = 0.0

        v0 = (b * A * shpejtesia / L) * np.sin(m * np.pi * x_rr / L)
        u[1, 1:-1] = u[0, 1:-1] + dt * v0[1:-1] + 0.5 * (cfl_nr ** 2) * (u[0, 2:] - 2.0 * u[0, 1:-1] + u[0, :-2])
        for n in range(1, nt):
            u[n + 1, 1:-1] = 2.0 * u[n, 1:-1] - u[n - 1, 1:-1] + (cfl_nr ** 2) * (u[n, 2:] - 2.0 * u[n, 1:-1] + u[n, :-2])

        u_sensor = np.array([np.interp(xs, x_rr, rresht) for rresht in u])
        gab_fushe = np.max(np.abs(u - zgjidhja_eksakte(x_rr[None, :], t_rr[:, None], shpejtesia)))
        return x_rr, t_rr, u, u_sensor, nt * (nr_pike - 1), gab_fushe

    # Testoj FDM-ne per rrjeta te ndryshme me CFL = 0.8.
    tab_fdm, n_zgjidhur = [], None
    for nv in [40, 80, 160, 320]:
        x_rr, t_rr, u_mat, u_s, n_upd, gab_f = simulim_fdm(nv, 0.8)
        gab_t = abs(gjej_kohen_kalimit(t_rr, u_s, u_prag) - t_ref)
        gab_u = np.max(np.abs(u_s - zgjidhja_eksakte(xs, t_rr)))
        kalon = (gab_t <= 0.00065 * L / c) and (gab_u <= 0.004 * A)
        if kalon and n_zgjidhur is None:
            n_zgjidhur = nv

        if nv == 80:
            plt.figure()
            plt.pcolormesh(x_rr, t_rr * 1000.0, u_mat, shading="auto")
            plt.colorbar(label="u [mm]")
            plt.ylabel("t [ms]")
            plt.xlabel("x [m]")
            plt.savefig("rezultate/detyra_2_figura.png")
            plt.close()

        tab_fdm.append({"N": nv, "dt_err": gab_t, "du_err": gab_u, "Fusha_MaxErr": gab_f, "Perditesime": n_upd, "Ploteson": kalon})

    df_fdm = pd.DataFrame(tab_fdm)
    df_fdm["Rendi_du"] = llogarit_rendin(df_fdm["du_err"])
    df_fdm.to_csv("rezultate/detyra_2_tabela.csv", index=False)

    plt.figure()
    for cfl_v in [0.8, 1.0, 1.05]:
        _, t_rr, u_0, _, _, _ = simulim_fdm(80, cfl_v, zhurme=0.0)
        _, _, u_1, _, _, _ = simulim_fdm(80, cfl_v, zhurme=1e-8)
        plt.semilogy(t_rr * 1000.0, np.max(np.abs(u_1 - u_0), axis=1) + 1e-16, label=f"r={cfl_v}")
    plt.ylabel("Max |du| [mm]")
    plt.xlabel("t [ms]")
    plt.legend()
    plt.savefig("rezultate/detyra_2_cfl.png")
    plt.close()

    c_plus5 = c * 1.05
    gjej_kohen_ref(c_plus5, u_prag)
    n_per = n_zgjidhur if n_zgjidhur is not None else 80
    simulim_fdm(n_per, 0.8, shpejtesia=c_plus5)


def logjistike_gd(X, y, lr=0.1, hapa=1500, lam=1.0):
    n, p = X.shape
    w, b = np.zeros(p), 0.0
    for _ in range(hapa):
        z = np.clip(X @ w + b, -40, 40)
        pr = 1.0 / (1.0 + np.exp(-z))
        w -= lr * ((X.T @ (pr - y)) / n + (lam / n) * w)
        b -= lr * np.mean(pr - y)
    pr_fund = 1.0 / (1.0 + np.exp(-np.clip(X @ w + b, -40, 40)))
    kosto = float(-np.mean(y * np.log(pr_fund + 1e-12) + (1.0 - y) * np.log(1.0 - pr_fund + 1e-12)))
    return w, b, kosto


def knn_nga_fillimi(X_tr, y_tr, X_te, k=5, metrika="euclidean", peshat_fqinj="distance"):
    # E shkrova vete k-NN-ne qe te shoh qarte llogaritjen e distancave dhe peshave.
    rez = []
    for pika in X_te:
        dist = np.sqrt(np.sum((X_tr - pika) ** 2, axis=1)) if metrika == "euclidean" else np.sum(np.abs(X_tr - pika), axis=1)
        fqinj_idx = sorted(range(len(dist)), key=lambda j: (dist[j], j))[:k]
        d_k, y_k = dist[fqinj_idx], y_tr[fqinj_idx]
        if peshat_fqinj == "uniform":
            peshat = np.ones(k)
        elif np.any(d_k == 0):
            peshat = np.where(d_k == 0, 1.0, 0.0)
        else:
            peshat = 1.0 / d_k
        rez.append(np.sum(peshat * (y_k == 1)) / np.sum(peshat))
    return np.array(rez)

# Detyra 3.1 Parashikimi i nje madhesie fizike

def detyra_3_1():
    df = pd.read_csv("regresion.csv")
    zhv = df[df["ndarja"] == "zhvillim"]
    X, y, grupet = zhv[["x", "z"]].values, zhv["y"].values, zhv["lot"].values
    gkf = GroupKFold(5)

    for tr, va in gkf.split(X, y, grupet):
        np.sqrt(np.mean((y[va] - np.mean(y[tr])) ** 2))
        Xtr_1 = np.column_stack([np.ones(len(tr)), X[tr]])
        Xva_1 = np.column_stack([np.ones(len(va)), X[va]])
        beta = np.linalg.lstsq(Xtr_1, y[tr], rcond=None)[0]
        np.sqrt(np.mean((y[va] - Xva_1 @ beta) ** 2))

    modelet = [("OLS", LinearRegression())]
    for a in [0.001, 0.01, 0.1, 1, 10]:
        modelet.append((f"Ridge({a})", Ridge(a)))
        modelet.append((f"Lasso({a})", Lasso(a, max_iter=100000, tol=1e-3)))

    # Vleresoj modelet me validim te kryqezuar sipas serive (GroupKFold).
    rez_cv = []
    for shkalla in [1, 2, 3, 5]:
        for emri_m, model_m in modelet:
            pipe = make_pipeline(PolynomialFeatures(shkalla, include_bias=False), StandardScaler(), model_m)
            piket = -cross_val_score(pipe, X, y, cv=gkf, groups=grupet, scoring="neg_root_mean_squared_error")
            rez_cv.append({"Shkalla": shkalla, "Modeli": emri_m, "RMSE": np.mean(piket), "Std": np.std(piket)})

    df_cv = pd.DataFrame(rez_cv)
    df_cv.to_csv("rezultate/detyra_3_1_cv.csv", index=False)

    me_i_mire = df_cv.loc[df_cv["RMSE"].idxmin()]
    shk_b = int(me_i_mire["Shkalla"])
    pipe_b = make_pipeline(PolynomialFeatures(shk_b, include_bias=False), StandardScaler(), dict(modelet)[me_i_mire["Modeli"]])

    cross_val_score(pipe_b, X, y, cv=gkf, groups=grupet, scoring="neg_root_mean_squared_error")
    cross_val_score(pipe_b, X, y, cv=KFold(5, shuffle=True, random_state=SEED), scoring="neg_root_mean_squared_error")

    pipe_b.fit(X, y)
    tab_val = []
    plt.figure()
    for bashkesia in ["prova", "ekstrapolim"]:
        sub = df[df["ndarja"] == bashkesia]
        y_true = sub["y"].values
        y_pred = pipe_b.predict(sub[["x", "z"]].values)
        err = y_true - y_pred
        rmse_per_lot = [np.sqrt(np.mean((grp["y"].values - pipe_b.predict(grp[["x", "z"]].values)) ** 2)) for _, grp in sub.groupby("lot")]
        tab_val.append({"Bashkesia": bashkesia, "RMSE": np.sqrt(np.mean(err ** 2)), "MAE": np.mean(np.abs(err)), "Max_Lot_RMSE": max(rmse_per_lot)})
        plt.scatter(y_pred, err, label=bashkesia)

    pd.DataFrame(tab_val).to_csv("rezultate/detyra_3_1_tabela.csv", index=False)
    plt.axhline(0, color="k", linestyle="--")
    plt.ylabel("Mbetja [Ω]")
    plt.xlabel("y_pred [Ω]")
    plt.legend()
    plt.savefig("rezultate/detyra_3_1_mbetjet.png")
    plt.close()

    for tr, va in gkf.split(X, y, grupet):
        Xtr_a = zhv.iloc[tr][["x", "z_aux"]].values.copy()
        Xva_a = zhv.iloc[va][["x", "z_aux"]].values.copy()
        Xva_a[:, 1] += 1.2
        pipe_b.fit(Xtr_a, y[tr]).predict(Xva_a)


# Detyra 3.2 Klasifikimi dhe vendimi  nen kosto te pabarabarta  

def detyra_3_2():
    df = pd.read_csv("klasifikim.csv")
    zhv = df[df["ndarja"] == "zhvillim"]
    kolonat = ["x1", "x2", "x3", "x4"]
    X, y, grupet = zhv[kolonat].values, zhv["klasa"].values, zhv["lot"].values

    def llogarit_kosto(yt, yp):
        return (10 * np.sum((yt == 1) & (yp == 0)) + np.sum((yt == 0) & (yp == 1))) / len(yt) * 100.0

    Xs = StandardScaler().fit_transform(X[:60])
    logjistike_gd(Xs, y[:60])
    LogisticRegression(C=1.0).fit(Xs, y[:60]).predict_proba(Xs[:5])[:, 1]
    KNeighborsClassifier(5, weights="distance").fit(Xs, y[:60]).predict_proba(Xs[:5])[:, 1]
    knn_nga_fillimi(Xs, y[:60], Xs[:5])

    sgkf = StratifiedGroupKFold(5)
    rez_cv, oof_te_gjitha = [], {}

    for k in [3, 5, 11, 15, 21]:
        for metrika in ["euclidean", "manhattan"]:
            for pesha in ["uniform", "distance"]:
                pipe = make_pipeline(StandardScaler(), KNeighborsClassifier(k, metric=metrika, weights=pesha))
                oof_p = cross_val_predict(pipe, X, y, cv=sgkf, groups=grupet, method="predict_proba")[:, 1]
                rez_cv.append({"k": k, "Metrika": metrika, "Pesha": pesha, "AP": average_precision_score(y, oof_p)})
                oof_te_gjitha[(k, metrika, pesha)] = oof_p

    df_cv = pd.DataFrame(rez_cv)
    df_cv.to_csv("rezultate/detyra_3_2_cv.csv", index=False)

    me_i_miri = df_cv.loc[df_cv["AP"].idxmax()]
    kb, mb, wb = int(me_i_miri["k"]), me_i_miri["Metrika"], me_i_miri["Pesha"]
    oof_b = oof_te_gjitha[(kb, mb, wb)]

    cross_val_predict(KNeighborsClassifier(kb, metric=mb, weights=wb), X, y, cv=sgkf, groups=grupet, method="predict_proba")[:, 1]

    # Zgjedh pragun qe ul koston mesatare ne validim.
    pragjet = np.linspace(0.05, 0.95, 91)
    kostot = [llogarit_kosto(y, oof_b >= t) for t in pragjet]
    t_opt = pragjet[np.argmin(kostot)]

    plt.figure()
    plt.plot(pragjet, kostot, label="Kosto")
    plt.axvline(t_opt, color="g", linestyle="--", label="t_opt")
    plt.axvline(0.5, color="r", linestyle=":", label="0.5")
    plt.ylabel("Kosto / 100")
    plt.xlabel("Pragu")
    plt.legend()
    plt.savefig("rezultate/detyra_3_2_kosto_prag.png")
    plt.close()

    cross_val_predict(make_pipeline(StandardScaler(), KNeighborsClassifier(kb, metric=mb, weights=wb)), zhv[kolonat + ["kontroll_pas"]].values, y, cv=sgkf, groups=grupet, method="predict_proba")[:, 1]

    model_final = make_pipeline(StandardScaler(), KNeighborsClassifier(kb, metric=mb, weights=wb)).fit(X, y)
    tab_test = []

    for bashkesia in ["prova", "prova_deplasuar"]:
        sub = df[df["ndarja"] == bashkesia]
        yt = sub["klasa"].values
        prob = model_final.predict_proba(sub[kolonat].values)[:, 1]
        yp = (prob >= t_opt).astype(int)
        tn, fp, fn, tp = confusion_matrix(yt, yp).ravel()
        tab_test.append({
            "Bashkesia": bashkesia, "AP": average_precision_score(yt, prob),
            "Kosto": llogarit_kosto(yt, yp), "Kosto_Sfond": llogarit_kosto(yt, np.zeros_like(yt)),
            "Precizioni": precision_score(yt, yp, zero_division=0),
            "Ndjeshmeria": recall_score(yt, yp, zero_division=0),
            "Bal_Acc": balanced_accuracy_score(yt, yp), "TN": tn, "FP": fp, "FN": fn, "TP": tp,
        })
        for idx_g in np.where(yt != yp)[0][:2]:
            x_sk = model_final.named_steps["standardscaler"].transform(sub[kolonat].values[idx_g:idx_g + 1])
            model_final.named_steps["kneighborsclassifier"].kneighbors(x_sk, n_neighbors=3)

    pd.DataFrame(tab_test).to_csv("rezultate/detyra_3_2_tabela.csv", index=False)

    # Kontrolloj ndikimin e vecorive me zhurme te k-NN.
    rng = np.random.default_rng(SEED)
    tab_zhurma = []
    for nz in [0, 4, 12]:
        Xz = X if nz == 0 else np.hstack([X, rng.normal(0, 1, (len(X), nz))])
        oof_z = cross_val_predict(make_pipeline(StandardScaler(), KNeighborsClassifier(15, weights="distance")), Xz, y, cv=sgkf, groups=grupet, method="predict_proba")[:, 1]
        raportet, kohet = [], []
        for tr, va in sgkf.split(Xz, y, grupet):
            sc = StandardScaler().fit(Xz[tr])
            knn_f = KNeighborsClassifier(15, weights="distance").fit(sc.transform(Xz[tr]), y[tr])
            X_va_s = sc.transform(Xz[va])
            t0 = time.time()
            d_fq, _ = knn_f.kneighbors(X_va_s, 15)
            knn_f.predict_proba(X_va_s)
            kohet.append((time.time() - t0) * 1000.0)
            raportet.append(np.mean((d_fq[:, 0] + 1e-12) / (d_fq[:, -1] + 1e-12)))
        tab_zhurma.append({"Zhurma": nz, "AP": average_precision_score(y, oof_z), "Kosto": llogarit_kosto(y, oof_z >= t_opt), "Koha_ms": np.sum(kohet), "d1_d15": np.mean(raportet)})

    pd.DataFrame(tab_zhurma).to_csv("rezultate/detyra_3_2_zhurma.csv", index=False)


if __name__ == "__main__":
    detyra_1()
    detyra_2()
    detyra_3_1()
    detyra_3_2()