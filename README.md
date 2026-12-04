# Dimenziócsökkentő algoritmusok empirikus hatékonyságvizsgálata multikollinearitás kezelésében

Szakdolgozathoz készült Python-projekt, amely négy dimenziócsökkentő eljárást – **PCA**, **metrikus MDS**, **t-SNE** és **autoencoder** – hasonlít össze abból a szempontból, hogy mennyire képesek megszüntetni a magyarázóváltozók közötti multikollinearitást, és közben mennyit őriznek meg az eredeti modell magyarázóerejéből és az adatok szerkezetéből.

Az elemzés három, eltérő jellegű adatbázison fut:

| Adatbázis | Fájl | Megfigyelések (tisztítás után) | Magyarázóváltozók (p) | Célváltozó | Feladat |
|---|---|---|---|---|---|
| **Concrete** | `Concrete_Data.xlsx` | 1005 | 8 | Nyomószilárdság (`CompressiveStrength`) | regresszió (OLS) |
| **Fat** | `FAT_Data.xlsx` | 251 | 14 | Testzsír-százalék (`BodyFat`) | regresszió (OLS) |
| **ESS** | `ESS2020.xlsx` | 1766 | 26 | Beoltatná-e magát (`GetVaccine`) | osztályozás (logit) |

## A módszertan röviden

1. **Adattisztítás** – hibás és hiányzó értékek kezelése, ferde változók logaritmálása, kategorikus változók dummy-kódolása (részletek lent).
2. **Standardizálás** – minden magyarázóváltozó nulla átlagú, egységnyi szórású lesz.
3. **A dimenziószám (q) megválasztása** – Kaiser-kritérium: a korrelációs mátrix 1-nél nagyobb sajátértékeinek száma (legalább 2). Mind a négy módszer ugyanazt a q-t kapja: Concrete → 4, Fat → 2, ESS → 12.
4. **Dimenziócsökkentés** a négy eljárással, a beágyazások (n × q koordináták) mentése.
5. **Értékelés** – a célváltozó modelljét az eredeti (standardizált) változókra és mind a négy beágyazásra is illesztjük, majd összevetjük őket:
   - **Multikollinearitás:** maximális és átlagos VIF, a korrelációs mátrix kondíciószáma (λmax / λmin);
   - **Magyarázóerő:** R² és korrigált R² (logitnál McFadden-féle pszeudo-R²), az eredeti R² megőrzött hányada, szignifikáns együtthatók aránya;
   - **Értelmezhetőség:** az új tengelyek mennyire írhatók fel az eredeti változók lineáris kombinációjaként (átlagos R²);
   - **Távolságmegőrzés:** a páronkénti távolságok Spearman-korrelációja az eredeti térrel és a módszerek között.
6. **Rangsorolás** – a módszerek adatbázisonkénti és kritériumonkénti rangsora (magyarázóerő, max VIF, távolságmegőrzés), majd összesített átlagos rang.

### Főbb eredmények

| Módszer | Átlagos rang (összesen) | Normált pontszám (0–1) | Végső helyezés |
|---|---|---|---|
| PCA | 1,33 | 0,96 | 1. |
| MDS | 1,89 | 0,83 | 2. |
| Autoencoder | 3,11 | 0,40 | 3. |
| t-SNE | 3,67 | 0,12 | 4. |

A PCA definíció szerint korrelálatlan főkomponenseket ad (VIF = 1), és mindhárom adatbázison ez őrizte meg legjobban a magyarázóerőt (az eredeti R² 64–75%-át). Az MDS az eredeti távolságszerkezetet tartotta meg a legjobban. A Fat adatbázison az autoencoder gyakorlatilag a PCA-val azonos magyarázóerőt ért el, a t-SNE viszont mindenhol a leggyengébb volt, mivel a lokális szomszédsági szerkezetre optimalizál, nem a globális varianciára. A részletes számok a `results/tables/` mappában találhatók.

## Projektszerkezet

```
szakdolgozat_cvcwq9/
├── data/
│   ├── raw/                  # eredeti Excel-fájlok
│   └── processed/            # tisztított CSV-k (data_prep.py kimenete)
├── results/
│   ├── embeddings/           # a módszerek beágyazásai: <adatbázis>_<módszer>_q<q>.csv
│   ├── tables/               # összehasonlító táblázatok (CSV + Excel)
│   └── figures/              # a szakdolgozat ábrái (PNG, 300 dpi)
├── src/
│   ├── config.py             # elérési utak, adatbázisok, hiperparaméterek
│   ├── data_prep.py          # betöltés, tisztítás, standardizálás, Kaiser-q
│   ├── pca.py                # főkomponens-elemzés
│   ├── mds.py                # metrikus MDS (SMACOF)
│   ├── tsne.py               # t-SNE
│   ├── autoencoder.py        # szimmetrikus autoencoder (MLPRegressor)
│   ├── evaluation.py         # mutatók számítása, összehasonlítás
│   └── figures.py            # ábrák és az összefoglaló Excel-táblázat
├── requirements.txt
└── README.md
```

## Telepítés

Python 3.10 vagy újabb szükséges.

```bash
git clone https://github.com/mlevente0703/szakdolgozat_cvcwq9.git
cd szakdolgozat_cvcwq9

python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

pip install -r requirements.txt
```

Felhasznált csomagok: numpy, pandas, scipy, scikit-learn (≥ 1.8), statsmodels, matplotlib, seaborn, openpyxl.

## Futtatás

A szkripteket a projekt gyökérkönyvtárából, modulként kell indítani (`python -m src.<modul>`). A teljes folyamat sorrendben:

```bash
# 1. Adattisztítás -> data/processed/*.csv
python -m src.data_prep

# 2. Dimenziócsökkentés mindhárom adatbázison -> results/embeddings/
for ds in concrete fat ess; do
    python -m src.pca $ds
    python -m src.mds $ds
    python -m src.tsne $ds
    python -m src.autoencoder $ds
done

# 3. Értékelés -> results/tables/comparison.csv, distance_corr_*.csv
python -m src.evaluation

# 4. Ábrák és összefoglaló Excel -> results/figures/, results/tables/osszehasonlitas.xlsx
python -m src.figures
```

Windows PowerShellben a 2. lépés ciklusa:

```powershell
foreach ($ds in "concrete", "fat", "ess") {
    python -m src.pca $ds; python -m src.mds $ds; python -m src.tsne $ds; python -m src.autoencoder $ds
}
```

A módszerszkriptek argumentum nélkül a `fat` adatbázison futnak. A `figures.py` nem futtatja újra a modelleket, csak a már elmentett beágyazásokat és táblázatokat olvassa be. A véletlenszerű lépések (MDS, t-SNE, autoencoder) a `RANDOM_STATE = 42` értékkel reprodukálhatók.

## Az egyes módszerek beállításai

Minden hiperparaméter a `src/config.py` fájlban módosítható.

| Módszer | Beállítás |
|---|---|
| **PCA** | a standardizált adatok korrelációs mátrixának első q sajátvektora (teljes SVD) |
| **MDS** | metrikus MDS, euklideszi távolság, SMACOF; 4 véletlen kezdés, max. 300 iteráció, a legkisebb stresszű marad |
| **t-SNE** | perplexitás 30, max. 1000 iteráció, PCA-alapú kezdőértékek, automatikus tanulási ráta |
| **Autoencoder** | p → H → q → H → p architektúra, H = max(16, 2q); tanh rejtett rétegek, lineáris kimenet, Adam, L2 = 10⁻⁴; korai leállítás 20%-os validációs hányaddal (türelem: 30 epoch); 5 kezdősúly, a legjobb validációs R²-ű marad. A beágyazás a szűk keresztmetszet (q neuronos réteg) aktivációja. |

## Adattisztítás

**Concrete**
- duplikált sorok törlése (1030 → 1005 sor);
- `MixID` keverékazonosító képzése az azonos összetételű sorokra (nem magyarázóváltozó);
- a kor (`Age`) erősen jobbra ferde, ezért logaritmálva (`LogAge`).

**Fat**
- a rögzített BMI és a súlyból/magasságból számolt BMI összevetése: egy irreális (< 50 hüvelyk) magasság javítása a BMI-ből visszaszámolva;
- a 0%-os testzsírú, élettanilag lehetetlen megfigyelés törlése;
- átváltás metrikus mértékegységekre (kg, cm).

**ESS 2020**
- az `Unknown` célváltozójú sorok törlése, a célváltozó 0/1 kódolása;
- az azonosító és a megye törlése (a megye a régióba ágyazott → tökéletes kollinearitás);
- munkaórák: a 100 feletti értékek a dolgozók mediánjával pótolva, a hiányzó = nem dolgozik → 0, új `Employed` jelző;
- internethasználat: hiányzó → 0, új `InternetUser` jelző;
- képzési évek: a 25 év feletti és a hiányzó értékek mediánnal pótolva;
- politikai médiafogyasztás: hiányzó → medián, felső korlát napi 600 perc;
- a percben mért változók `ln(1 + x)` transzformációja;
- kategorikus változók dummy-kódolása, a referenciakategória elhagyásával.

## Kimenetek

**`results/tables/`**
- `comparison.csv` – minden adatbázis × módszer kombináció összes mutatója;
- `distance_corr_<adatbázis>.csv` – a távolságmátrixok Spearman-korrelációja módszerpáronként;
- `osszehasonlitas.xlsx` – formázott összefoglaló munkafüzet (magyarázóerő, multikollinearitás, távolságmegőrzés, rangok, összesítés).

**`results/figures/`** – többek között:
- az eredeti változók VIF-értékei és a VIF módszerenként;
- a korrelációs mátrix kondíciószáma;
- magyarázóerő és megőrzött R²;
- távolságmegőrzés és Shepard-diagramok;
- a Fat adatbázis kétdimenziós beágyazásai;
- a multikollinearitás-csökkentés és a magyarázóerő közötti kompromisszum;
- a módszerek rangsora.

## Szerző

Molnár Levente ([`mlevente0703`](https://github.com/mlevente0703)) – 2026
