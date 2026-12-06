
# Simulime dhe Metoda Numerike & Machine Learning

Ky *repository* përmban zgjidhjen e tre detyrave të para në një skript të vetëm në Python (`detyra.py`), i cili punon me skedarët CSV lokale dhe ruan rezultatet kryesore në dosjen `rezultate/`.

## Përmbajtja e projektit

* `detyra.py` — Skripti kryesor që zbaton të treja detyrat me `seed = 42`.
* `kalibrim.csv` — Të dhënat e hyrjes për Detyrën 1 (kalibrim dhe kontroll).
* `regresion.csv` — Të dhënat e hyrjes për Detyrën 3.1 (parashikimi i rezistencës).
* `klasifikim.csv` — Të dhënat e hyrjes për Detyrën 3.2 (klasifikimi i mbinxehjes kalimtare).
* `rezultate/` — Dosja ku gjenerohen automatikisht 12 tabelat CSV dhe 5 grafikët PNG.

## Çfarë trajton skripti

1. **Detyra 1 — Kalibrimi i sondës rezistive:**
   * Krahasimi i modeleve `PWL`, `Poly1`, `Poly3` dhe `Poly6` me validim me blloqe dhe kontroll.
   * Analiza e kushtëzimit të matricës Vandermonde në `float32` dhe `float64` (me dhe pa shkallëzim).
   * Gjetja e rrënjëve me biseksion, metodën e Njutonit dhe `brentq`, si dhe llogaritja e derivatit numerik dhe integralit (trapez dhe Simpson).
2. **Detyra 2 — Teli i tendosur dhe superpozimi i valëve:**
   * Krahasimi i metodave modale Euler dhe RK4 për hapa të ndryshëm kohorë.
   * Simulimi FDM me `r = 0.8` për rrjeta të ndryshme, testi i stabilitetit CFL dhe kontrolli me shpejtësi `c + 5%`.
3. **Detyra 3 — Regresion dhe Klasifikim:**
   * **3.1:** Regresion me `GroupKFold` mbi `lot` duke krahasuar `OLS`, `Ridge` dhe `Lasso` në shkallë të ndryshme polinomiale, si dhe vlerësim në `prova` dhe `ekstrapolim`.
   * **3.2:** Klasifikim me `k-NN` dhe `StratifiedGroupKFold` mbi `lot`, optimizimi i pragut sipas kostove të pabarabarta (`FN = 10`, `FP = 1`), vlerësimi në `prova` dhe `prova_deplasuar`, dhe testi me veçori zhurmë.

## Instalimi dhe ekzekutimi

Instalo paketat e nevojshme:

```bash
pip install numpy pandas matplotlib scipy scikit-learn
