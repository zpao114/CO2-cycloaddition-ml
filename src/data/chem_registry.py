"""chem_registry.py - strict name -> SMILES registry for the CO2 cycloaddition data.

Single source of truth for every substrate / product / catalyst / solvent name
that occurs in the modeling table (data/processed/co2_drfp.csv).

Rules
-----
* Lookup is EXACT (after whitespace strip).  There is no substring / fuzzy
  matching.  An unknown name raises KeyError so that new names are reviewed by
  a human instead of silently inheriting another molecule's structure.
* Every entry carries a confidence tier:
    exact       the name defines one structure (counter-ion included)
    literal     generic name read literally (e.g. "imidazolium" -> parent
                1H-imidazol-3-ium); the real compound in the source may be a
                substituted analogue
    partial     multi-component name; only the defined component(s) encoded
    unresolved  no single molecular structure can be assigned (polymers,
                supported / heterogeneous materials, incomplete names)
* Salts are written as 'cation.anion' so that 107_merge_substrate_xtb.py can
  split them into cation / anion fragments.  Charges must balance for 'exact'
  salts (checked in tools/validate_chem_registry.py).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional


@dataclass(frozen=True)
class Entry:
    smiles: Optional[str]
    tier: str
    note: str = ""


E = Entry
TBA = "CCCC[N+](CCCC)(CCCC)CCCC"
BMIM = "CCCCn1cc[n+](C)c1"

# --------------------------------------------------------------------------
# Substrates (epoxides, 3-membered ring) and products (1,3-dioxolan-2-ones)
# --------------------------------------------------------------------------
SUBSTRATES: Dict[str, Entry] = {
    "Styrene oxide":            E("C1OC1c1ccccc1", "exact"),
    "Propylene oxide":          E("CC1CO1", "exact"),
    "Epichlorohydrin":          E("ClCC1CO1", "exact"),
    "Cyclohexene oxide":        E("C1CCC2OC2C1", "exact", "7-oxabicyclo[4.1.0]heptane"),
    "Isopropyl glycidyl ether": E("CC(C)OCC1CO1", "exact"),
}

PRODUCTS: Dict[str, Entry] = {
    "4-phenyl-1,3-dioxolan-2-one":              E("O=C1OCC(c2ccccc2)O1", "exact"),
    "4-methyl-1,3-dioxolan-2-one":              E("CC1COC(=O)O1", "exact"),
    "4-(chloromethyl)-1,3-dioxolan-2-one":      E("ClCC1COC(=O)O1", "exact"),
    "hexahydrobenzo[d][1,3]dioxol-2-one":       E("O=C1OC2CCCCC2O1", "exact"),
    "4-(isopropoxymethyl)-1,3-dioxolan-2-one":  E("CC(C)OCC1COC(=O)O1", "exact"),
}

# --------------------------------------------------------------------------
# Solvents
# --------------------------------------------------------------------------
SOLVENTS: Dict[str, Entry] = {
    "acetonitrile":    E("CC#N", "exact"),
    "water":           E("O", "exact"),
    "ethyl acetate":   E("CCOC(C)=O", "exact"),
    "dichloromethane": E("ClCCl", "exact", "old table also held ClCCCl (1,2-DCE) for 52 rows"),
    "hexane":          E("CCCCCC", "exact"),
    "DMF":             E("CN(C)C=O", "exact"),
    "ethanol":         E("CCO", "exact"),
    "methanol":        E("CO", "exact"),
    "THF":             E("C1CCOC1", "exact"),
    "toluene":         E("Cc1ccccc1", "exact"),
    "cyclohexane":     E("C1CCCCC1", "exact"),
    "chlorobenzene":   E("Clc1ccccc1", "exact"),
    "diethyl ether":   E("CCOCC", "exact"),
    "acetone":         E("CC(C)=O", "exact"),
    "DMSO":            E("CS(C)=O", "exact"),
    "1,4-dioxane":     E("C1COCCO1", "exact", "old table held tetrahydropyran"),
    "chloroform":      E("ClC(Cl)Cl", "exact"),
    "isopropanol":     E("CC(C)O", "exact"),
    "1,2-dichloroethane": E("ClCCCl", "exact"),
    "1,2-dichlorobenzene": E("Clc1ccccc1Cl", "exact"),
    "butanone":        E("CCC(C)=O", "exact"),
    "benzonitrile":    E("N#Cc1ccccc1", "exact"),
    "N-methyl-2-pyrrolidone": E("CN1CCCC1=O", "exact"),
    "1,2-dimethoxyethane": E("COCCOC", "exact"),
    "dimethyl carbonate": E("COC(=O)OC", "exact"),
    "n-heptane":       E("CCCCCCC", "exact"),
    "mesitylene":      E("Cc1cc(C)cc(C)c1", "exact"),
    "2-methyltetrahydrofuran": E("CC1CCCO1", "exact"),
    "decane":          E("CCCCCCCCCC", "exact"),
    "ionic liquid (IL)": E(None, "unresolved", "generic class, no structure"),
    "无溶剂":           E(None, "exact", "solvent-free: no solvent component"),
}

# --------------------------------------------------------------------------
# Catalysts / additives
# --------------------------------------------------------------------------
CATALYSTS: Dict[str, Entry] = {
    # quaternary ammonium / phosphonium / stibonium
    "tetrabutylammonium bromide":   E(TBA + ".[Br-]", "exact"),
    "tetra-(n-butyl)ammonium iodide": E(TBA + ".[I-]", "exact"),
    "tetrabutylammonium iodide":    E(TBA + ".[I-]", "exact"),
    "tetrabutylammonium chloride":  E(TBA + ".[Cl-]", "exact"),
    "tetra-(n-butyl)ammonium hydroxide": E(TBA + ".[OH-]", "exact"),
    "tetraethylammonium bromide":   E("CC[N+](CC)(CC)CC.[Br-]", "exact"),
    "tetra-n-propylammonium bromide": E("CCC[N+](CCC)(CCC)CCC.[Br-]", "exact"),
    "tetramethylammonium bromide":  E("C[N+](C)(C)C.[Br-]", "exact"),
    "tetraheptylammonium bromide":  E("CCCCCCC[N+](CCCCCCC)(CCCCCCC)CCCCCCC.[Br-]", "exact"),
    "tetrahexylammonium bromide":   E("CCCCCC[N+](CCCCCC)(CCCCCC)CCCCCC.[Br-]", "exact"),
    "tetraoctyl ammonium bromide":  E("CCCCCCCC[N+](CCCCCCCC)(CCCCCCCC)CCCCCCCC.[Br-]", "exact"),
    "tetramethylammonium picolinate": E("C[N+](C)(C)C.O=C([O-])c1ccccn1", "exact"),
    "N-trimethylethan-1-aminium iodide": E("CC[N+](C)(C)C.[I-]", "exact", "ethyltrimethylammonium iodide"),
    "N-trimethylanilinium bromide": E("C[N+](C)(C)c1ccccc1.[Br-]", "exact"),
    "phenyltrimethylammonium tribromide": E("C[N+](C)(C)c1ccccc1.[Br-].BrBr", "exact",
                                                "Br3- written as Br- + Br2 (RDKit cannot parse [Br3-])"),
    "choline iodide":               E("C[N+](C)(C)CCO.[I-]", "exact"),
    "tri-n-butyl(2-hydroxyethyl)ammonium iodide": E("CCCC[N+](CCCC)(CCCC)CCO.[I-]", "exact"),
    "octyl-(2-hydroxyethyl)-dimethylammonium bromide": E("CCCCCCCC[N+](C)(C)CCO.[Br-]", "exact"),
    "N,N-dimethyl-N(pyrenyl-1-methyl) dodecan-1-ammonium bromide":
        E("CCCCCCCCCCCC[N+](C)(C)Cc1ccc2ccc3cccc4ccc1c2c34.[Br-]", "exact"),
    "triethanolammonium iodide":    E("OCC[NH+](CCO)CCO.[I-]", "exact"),
    "2-morpholinoethanol hydriodide": E("OCC[NH+]1CCOCC1.[I-]", "exact"),
    "1-ethyl-1-methylpyrrolidinium bromide": E("CC[N+]1(C)CCCC1.[Br-]", "exact"),
    "1-methyl-1-N-propylpyrrolidinium bromide": E("CCC[N+]1(C)CCCC1.[Br-]", "exact"),
    "1-butyl-1-methylpiperidinium bromide": E("CCCC[N+]1(C)CCCCC1.[Br-]", "exact"),
    "1-methylpiperidinium bromide": E("C[NH+]1CCCCC1.[Br-]", "exact"),
    "tri-n-butyl(2-hydroxyethyl)phosphonium iodide": E("CCCC[P+](CCCC)(CCCC)CCO.[I-]", "exact"),
    "tetraphenylphosphonium bromide": E("c1ccc([P+](c2ccccc2)(c2ccccc2)c2ccccc2)cc1.[Br-]", "exact",
                                        "old table held only 3 phenyls"),
    "tetraphenylstibonium bromide": E("c1ccc([Sb+](c2ccccc2)(c2ccccc2)c2ccccc2)cc1.[Br-]", "exact",
                                      "old table held only 3 phenyls"),
    "(triphenylphosphoranylidene)acetaldehyde": E("O=CC=P(c1ccccc1)(c1ccccc1)c1ccccc1", "exact",
                                                  "neutral stabilised ylide"),
    "choline chloride-PEG600":      E("C[N+](C)(C)CCO.[Cl-]", "partial", "PEG600 component omitted"),
    "methyltrioctylammonium hydroquinolate":
        E("CCCCCCCC[N+](C)(CCCCCCCC)CCCCCCCC", "partial", "anion identity unclear; cation only"),

    # imidazolium / pyridinium ionic liquids
    "1-butyl-3-methylimidazolium bromide": E(BMIM + ".[Br-]", "exact"),
    "[BMIM]Br":                     E(BMIM + ".[Br-]", "exact"),
    "BMIM":                         E(BMIM, "exact", "cation only; counter-ion not stated"),
    "1-ethyl-3-methylimidazolium bromide": E("CCn1cc[n+](C)c1.[Br-]", "exact"),
    "1-hexyl-3-methylimidazolium tetrafluoroborate": E("CCCCCCn1cc[n+](C)c1.F[B-](F)(F)F", "exact"),
    "1-hexyl-3-methylimidazolium hydrogencarbonate": E("CCCCCCn1cc[n+](C)c1.OC(=O)[O-]", "exact"),
    "1-butyl-3-methylimidazolium alanine": E(BMIM + ".CC(N)C(=O)[O-]", "exact",
                                             "alaninate; stereo not stated"),
    "4-(N-imidazolyl)butyric acid hydrobromide": E("OC(=O)CCCn1cc[nH+]c1.[Br-]", "exact"),
    "3-hydroxy-N-octylpyridinium iodide": E("CCCCCCCC[n+]1cccc(O)c1.[I-]", "exact",
                                            "old table held the 4-hydroxy isomer"),
    "ethylpyridinium bromide":      E("CC[n+]1ccccc1.[Br-]", "exact"),
    "1-methyl-3-(3-phenylthioureido)pyridinium iodide":
        E("C[n+]1cccc(NC(=S)Nc2ccccc2)c1.[I-]", "exact"),
    "imidazolium":                  E("c1c[nH+]c[nH]1", "literal", "parent 1H-imidazol-3-ium"),
    "imidazolium bromide":          E("c1c[nH+]c[nH]1.[Br-]", "literal", "parent imidazolium"),
    "imidazolium chloride":         E("c1c[nH+]c[nH]1.[Cl-]", "literal", "parent imidazolium"),
    "pyridinium":                   E("c1cc[nH+]cc1", "literal", "parent pyridinium"),
}

CATALYSTS.update({
    # neutral organics / organocatalysts
    "pyridine":                     E("c1ccncc1", "exact"),
    "DMAP":                         E("CN(C)c1ccncc1", "exact", "4-(dimethylamino)pyridine; old table held a diamine"),
    "triethylamine":                E("CCN(CC)CC", "exact"),
    "DABCO":                        E("C1CN2CCN1CC2", "exact"),
    "triphenylphosphine":           E("c1ccc(P(c2ccccc2)c2ccccc2)cc1", "exact"),
    "1,8-diazabicyclo[5.4.0]undec-7-ene": E("C1CCC2=NCCCN2CC1", "exact", "DBU; old table lacked the C=N"),
    "1,1,3,3-tetramethylguanidine": E("CN(C)C(=N)N(C)C", "exact"),
    "18-crown-6 ether":             E("C1COCCOCCOCCOCCOCCO1", "exact"),
    "2,4,6-triamino-s-triazine":    E("Nc1nc(N)nc(N)n1", "exact"),
    "L-arginine":                   E("N[C@@H](CCCNC(N)=N)C(=O)O", "exact", "old table held a nitro-lysine analogue"),
    "N-bromosuccinimide":           E("O=C1CCC(=O)N1Br", "exact"),
    "dibenzoyl peroxide":           E("O=C(OOC(=O)c1ccccc1)c1ccccc1", "exact"),
    "tetrahydroxydiboron":          E("OB(O)B(O)O", "exact"),
    "ethylenediaminetetraacetic acid": E("OC(=O)CN(CCN(CC(O)=O)CC(O)=O)CC(O)=O", "exact"),
    "2,5-dihydroxyterephthalohydrazide": E("NNC(=O)c1cc(O)c(C(=O)NN)cc1O", "exact"),
    "tetrahydrofuran-2,5-dimethanol": E("OCC1CCC(CO)O1", "exact", "old table held methanol"),
    "salen":                        E("Oc1ccccc1C=NCCN=Cc1ccccc1O", "literal", "H2salen ligand; metal not stated"),
    "Jacobsen Co-salen":            E("CC(C)(C)c1cc(C=NC2CCCCC2N=Cc2cc(C(C)(C)C)cc(C(C)(C)C)c2O)c(O)c(C(C)(C)C)c1.[Co+2]",
                                      "partial", "ligand (H2) + Co(II); not a coordination-bonded graph"),
    "bromopentacarbonylrhenium":    E("Br[Re]([C-]#[O+])([C-]#[O+])([C-]#[O+])([C-]#[O+])[C-]#[O+]", "exact"),

    # inorganic salts
    "zinc dibromide":               E("[Zn+2].[Br-].[Br-]", "exact"),
    "zinc chloride":                E("[Zn+2].[Cl-].[Cl-]", "exact"),
    "zinc diiodide":                E("[Zn+2].[I-].[I-]", "exact"),
    "zinc iodide":                  E("[Zn+2].[I-].[I-]", "exact"),
    "zinc acetate":                 E("[Zn+2].CC(=O)[O-].CC(=O)[O-]", "exact", "old table lacked one acetate"),
    "potassium iodide":             E("[K+].[I-]", "exact"),
    "lithium bromide":              E("[Li+].[Br-]", "exact"),
    "sodium bromide":               E("[Na+].[Br-]", "exact"),
    "sodium iodide":                E("[Na+].[I-]", "exact"),
    "sodium chloride":              E("[Na+].[Cl-]", "exact"),
    "iron(II) chloride":            E("[Fe+2].[Cl-].[Cl-]", "exact"),
    "iron(III) chloride":           E("[Fe+3].[Cl-].[Cl-].[Cl-]", "exact"),
    "nickel(II) chloride":          E("[Ni+2].[Cl-].[Cl-]", "exact"),
    "magnesium chloride":           E("[Mg+2].[Cl-].[Cl-]", "exact"),
    "aluminum chloride":            E("[Al+3].[Cl-].[Cl-].[Cl-]", "exact"),
    "cobalt(II) nitrate":           E("[Co+2].[O-][N+](=O)[O-].[O-][N+](=O)[O-]", "exact"),
    "magnesium oxide":              E("[Mg]=O", "exact", "gas-phase MgO diatomic proxy; old table held [Mg]O (HMgO)"),
    "zinc phenanthroline dione":    E("[Zn+2].O=C1C(=O)c2cccnc2-c2ncccc12", "partial",
                                      "Zn(II) + 1,10-phenanthroline-5,6-dione; counter-anion not stated"),

    # no single molecular structure can be assigned
    "copper cobaltite":             E(None, "unresolved", "mixed-metal oxide, composition not given"),
    "Al-salan complex":             E(None, "unresolved", "ligand substituents not given"),
    "BrTBDPEG150TBDBr":             E(None, "unresolved", "PEG-supported TBD bromide (polymer)"),
    "PEG6000(NBu3Br)2":             E(None, "unresolved", "PEG-supported ammonium bromide (polymer)"),
    "polyethylene glycol-supported hexaalkylguanidinium bromide":
                                    E(None, "unresolved", "polymer-supported; old table held ethylene glycol"),
    "bis(2-hydroxyethyl) bis-(quaternary ammonium)iodide":
                                    E(None, "unresolved", "incomplete name"),
    "cobalt-impregnated 2D material": E(None, "unresolved", "heterogeneous material"),
    "silanol catalyst":             E(None, "unresolved", "generic class"),
})

# Discrete, fully specified compounds that the raw Reaxys records name as
# stated reagents (added with the strict 101_clean.py extractor).
CATALYSTS.update({
    # inorganic salts
    "calcium iodide":               E("[Ca+2].[I-].[I-]", "exact"),
    "calcium chloride":             E("[Ca+2].[Cl-].[Cl-]", "exact"),
    "potassium bromide":            E("[K+].[Br-]", "exact"),
    "indium(III) bromide":          E("[In+3].[Br-].[Br-].[Br-]", "exact"),
    "chromium dichloride":          E("[Cr+2].[Cl-].[Cl-]", "exact"),
    "cobalt chloride":              E("[Co+2].[Cl-].[Cl-]", "exact"),
    "copper(II) chloride":          E("[Cu+2].[Cl-].[Cl-]", "exact"),
    "tin(IV) chloride":             E("[Sn+4].[Cl-].[Cl-].[Cl-].[Cl-]", "exact"),
    # quaternary onium / ionic liquids
    "choline chloride":             E("C[N+](C)(C)CCO.[Cl-]", "exact"),
    "tetrabutylphosphonium bromide": E("CCCC[P+](CCCC)(CCCC)CCCC.[Br-]", "exact"),
    "tetrabutylammonium fluoride":  E(TBA + ".[F-]", "exact"),
    "tetrabutylammonium hydroxide": E(TBA + ".[OH-]", "exact"),
    "benzyltrimethylammonium bromide": E("C[N+](C)(C)Cc1ccccc1.[Br-]", "exact"),
    "benzyl triethylammonium bromide": E("CC[N+](CC)(CC)Cc1ccccc1.[Br-]", "exact"),
    "methyltributylammonium bromide": E("CCCC[N+](C)(CCCC)CCCC.[Br-]", "exact"),
    "tetraoctylammonium bromide":   E("CCCCCCCC[N+](CCCCCCCC)(CCCCCCCC)CCCCCCCC.[Br-]", "exact"),
    "1-ethyl-3-methylimidazolium chloride": E("CCn1cc[n+](C)c1.[Cl-]", "exact"),
    "1-ethyl-3-methylimidazolium iodide":   E("CCn1cc[n+](C)c1.[I-]", "exact"),
    "1-butyl-3-methylimidazolium chloride": E(BMIM + ".[Cl-]", "exact"),
    "1-butyl-3-methylimidazolium iodide":   E(BMIM + ".[I-]", "exact"),
    "1-benzyl-3-butylimidazolium bromide":  E("CCCCn1cc[n+](Cc2ccccc2)c1.[Br-]", "exact"),
    "1-octadecyl-3-methylimidazolium bromide":
        E("CCCCCCCCCCCCCCCCCCn1cc[n+](C)c1.[Br-]", "exact"),
    "1-(3-aminopropyl)-3-butylimidazolium iodide": E("CCCCn1cc[n+](CCCN)c1.[I-]", "exact"),
    "1,1,3,3-tetramethylguanidine hydrobromide":   E("CN(C)C(=[NH2+])N(C)C.[Br-]", "exact"),
    # organic bases / additives
    "tri-n-butylamine":             E("CCCCN(CCCC)CCCC", "exact"),
    "4-dimethylaminopyridine":      E("CN(C)c1ccncc1", "exact"),
    "1,4-diazabicyclo[2.2.2]octane": E("C1CN2CCN1CC2", "exact"),
    "TBD":                          E("C1CN=C2NCCCN2C1", "exact", "1,5,7-triazabicyclo[4.4.0]dec-5-ene"),
    "MTBD":                         E("CN1CCCN2CCCN=C12", "exact", "7-methyl-TBD"),
    "biphenyl":                     E("c1ccc(-c2ccccc2)cc1", "exact"),
    "benzyl bromide":               E("BrCc1ccccc1", "exact"),
    "phenol":                       E("Oc1ccccc1", "exact"),
    "4-methoxyphenol":              E("COc1ccc(O)cc1", "exact"),
    "3-(aminomethyl)phenol":        E("NCc1cccc(O)c1", "exact"),
    "2-pyridinemethanol":           E("OCc1ccccn1", "exact"),
    "picolinic acid":               E("OC(=O)c1ccccn1", "exact"),
    "3-dimethylamino-1-propanol":   E("CN(C)CCCO", "exact"),
    "acetic acid":                  E("CC(=O)O", "exact"),
    "formic acid":                  E("OC=O", "exact"),
    "glycerol":                     E("OCC(O)CO", "exact"),
    "pentaerythritol":              E("OCC(CO)(CO)CO", "exact"),
    "betaine":                      E("C[N+](C)(C)CC(=O)[O-]", "exact"),
    "L-histidine":                  E("N[C@@H](Cc1c[nH]cn1)C(=O)O", "exact"),
    "L-phenylalanine":              E("N[C@@H](Cc1ccccc1)C(=O)O", "exact"),
    "tris(4-bromophenyl)amine":     E("Brc1ccc(N(c2ccc(Br)cc2)c2ccc(Br)cc2)cc1", "exact"),
    "1,2,4,5-tetrakis(bromomethyl)benzene": E("BrCc1cc(CBr)c(CBr)cc1CBr", "exact"),
    "4-tert-butylbenzyl bromide":   E("CC(C)(C)c1ccc(CBr)cc1", "exact"),
})

# Second batch: discrete, fully named compounds that were left in the repair list
# of 101_clean.py.  Solid materials (Zn, Cu, ZnO, magnesia, MOFs, zeolites), names
# without a defined oxidation state (antimony chloride, cobalt acetylacetonate) and
# hydrohalides whose protonation site is not unique (biguanides) are NOT added.
_PH3 = "c1ccccc1"
CATALYSTS.update({
    # inorganic salts / small molecules
    "calcium bromide":              E("[Ca+2].[Br-].[Br-]", "exact"),
    "indium(III) chloride":         E("[In+3].[Cl-].[Cl-].[Cl-]", "exact"),
    "lead(II) chloride":            E("[Pb+2].[Cl-].[Cl-]", "exact"),
    "nickel(II) iodide":            E("[Ni+2].[I-].[I-]", "exact"),
    "caesium bromide":              E("[Cs+].[Br-]", "exact"),
    "yttrium(III) chloride":        E("[Y+3].[Cl-].[Cl-].[Cl-]", "exact"),
    "lanthanum(III) chloride":      E("[La+3].[Cl-].[Cl-].[Cl-]", "exact"),
    "molybdenum(V) chloride":       E("[Mo+5].[Cl-].[Cl-].[Cl-].[Cl-].[Cl-]", "exact"),
    "potassium hydroxide":          E("[K+].[OH-]", "exact"),
    "ammonium hydroxide":           E("[NH4+].[OH-]", "exact"),
    "potassium carbonate":          E("[K+].[K+].[O-]C([O-])=O", "exact"),
    "potassium triiodide":          E("[K+].I[I-]I", "exact"),
    "hydrogen bromide":             E("Br", "exact"),
    "hydrogen iodide":              E("I", "exact"),
    "iodine":                       E("II", "exact"),
    "sodium hexamethyldisilazane":  E("[Na+].C[Si](C)(C)[N-][Si](C)(C)C", "exact"),
    "bis(acetylacetonate)nickel(II)":
        E("[Ni+2].CC(=O)[CH-]C(C)=O.CC(=O)[CH-]C(C)=O", "exact"),
    "bis(cyclopentadienyl)titanium dichloride":
        E("[Ti+4].[Cl-].[Cl-].c1cc[cH-]c1.c1cc[cH-]c1", "exact"),
    "Ni(cyclam)Br2":               E("[Ni+2].[Br-].[Br-].C1CNCCNCCCNCCNC1", "exact"),
    "tetrabutylammonium molybdate(VI)":
        E(TBA + "." + TBA + ".[O-][Mo](=O)(=O)[O-]", "exact"),
    # neutral organics
    "imidazole":                    E("c1c[nH]cn1", "exact"),
    "2-aminopyridine":              E("Nc1ccccn1", "exact"),
    "1-ethyl-1H-pyrazole":          E("CCn1cccn1", "exact"),
    "Triphenylphosphine oxide":     E("O=P(" + _PH3 + ")(" + _PH3 + ")" + _PH3, "exact"),
    "rac-Pro-OH":                   E("OC(=O)C1CCCN1", "exact", "racemic proline"),
    "di(naphthalen-1-yl)silanediol":
        E("O[Si](O)(c1cccc2ccccc12)c1cccc2ccccc12", "exact"),
    "1,2-bis(5-t-butyl-salicylideneamino)benzene":
        E("CC(C)(C)c1ccc(O)c(C=Nc2ccccc2N=Cc2cc(C(C)(C)C)ccc2O)c1", "exact", "salophen ligand, metal not stated"),
    "5,15,10,20-tetraphenylporphyrin":
        E("c1ccc(cc1)-c1c2ccc(n2)c(-c2ccccc2)c2ccc([nH]2)c(-c2ccccc2)c2ccc(n2)c(-c2ccccc2)c2ccc1[nH]2", "exact"),
    # zwitterions
    "3-oxidophenyltrimethylammonium": E("C[N+](C)(C)c1cccc([O-])c1", "exact"),
    "1,3-di-tert-butylimidazolium-2-carboxylate":
        E("CC(C)(C)n1cc[n+](C(C)(C)C)c1C(=O)[O-]", "exact"),
    # ammonium / phosphonium / pyridinium
    "tetrabutylphosphonium iodide":  E("CCCC[P+](CCCC)(CCCC)CCCC.[I-]", "exact"),
    "dodecyltributylphosphonium bromide":
        E("CCCCCCCCCCCC[P+](CCCC)(CCCC)CCCC.[Br-]", "exact"),
    "methyl-triphenylphosphonium iodide": E("C[P+](" + _PH3 + ")(" + _PH3 + ")" + _PH3 + ".[I-]", "exact"),
    "butyl(triphenyl)phosphonium iodide":
        E("CCCC[P+](" + _PH3 + ")(" + _PH3 + ")" + _PH3 + ".[I-]", "exact"),
    "(2-carboxyethyl)triphenylphosphonium bromide":
        E("OC(=O)CC[P+](" + _PH3 + ")(" + _PH3 + ")" + _PH3 + ".[Br-]", "exact"),
    "(2-hydroxyethyl)triethylammonium bromide": E("OCC[N+](CC)(CC)CC.[Br-]", "exact"),
    "(2-hydroxyethyl)tributylammonium bromide": E("OCC[N+](CCCC)(CCCC)CCCC.[Br-]", "exact"),
    "ethyltriethanolammonium bromide": E("CC[N+](CCO)(CCO)CCO.[Br-]", "exact"),
    "triethanolammonium bromide":   E("OCC[NH+](CCO)CCO.[Br-]", "exact"),
    "tert-butylammonium bromide":   E("CC(C)(C)[NH3+].[Br-]", "exact"),
    "dicyclohexylammonium iodide":  E("C1CCC(CC1)[NH2+]C1CCCCC1.[I-]", "exact"),
    "N,N,N-trimethylanilinium bromide": E("C[N+](C)(C)" + _PH3 + ".[Br-]", "exact"),
    "N,N-dimethylpyrrolidinium bromide": E("C[N+]1(C)CCCC1.[Br-]", "exact"),
    "N-dodecyl-N-methylmorpholinium bromide": E("CCCCCCCCCCCC[N+]1(C)CCOCC1.[Br-]", "exact"),
    "cetylpyridinium bromide":      E("CCCCCCCCCCCCCCCC[n+]1ccccc1.[Br-]", "exact"),
    "4-(dimethylamino)-N-iodopyridinium bromide": E("CN(C)c1cc[n+](I)cc1.[Br-]", "exact"),
    "(n-butyl)pyridinium tetrachloroindate": E("CCCC[n+]1ccccc1.Cl[In-](Cl)(Cl)Cl", "exact"),
    "tris(dimethylamino)cyclopropenium chloride":
        E("CN(C)C1=C(N(C)C)[C+]1N(C)C.[Cl-]", "exact"),
    # guanidinium
    "pentabutyl propyl guanidinium chloride":
        E("CCCCN(CCCC)C(=[N+](CCCC)CCCC)N(CCCC)CCC.[Cl-]", "exact"),
    "hexabutylguanidinium chloride":
        E("CCCCN(CCCC)C(=[N+](CCCC)CCCC)N(CCCC)CCCC.[Cl-]", "exact"),
    "1-butyl-2,2,3-trimethylguanidinium iodide":
        E("CCCCNC(NC)=[N+](C)C.[I-]", "exact"),
    # imidazolium
    "3-ethyl-1-methyl-1H-imidazol-3-ium bromide": E("CCn1cc[n+](C)c1.[Br-]", "exact"),
    "1-(3-aminopropyl)-3-butylimidazolium bromide": E("CCCCn1cc[n+](CCCN)c1.[Br-]", "exact"),
    "1-(2-hydroxyethyl)-3-butylimidazolium bromide": E("CCCCn1cc[n+](CCO)c1.[Br-]", "exact"),
    "1-methyl-2-ethyl-3-butylimidazolium bromide": E("CCCCn1cc[n+](C)c1CC.[Br-]", "exact"),
    "butylmethylimidazolium hexafluorophosphate": E(BMIM + ".F[P-](F)(F)(F)(F)F", "exact"),
    "1-octyl-3-methylimidazolium tetrafluoroborate":
        E("CCCCCCCCn1cc[n+](C)c1.F[B-](F)(F)F", "exact"),
    "1-butyl-3-methylimidazolium hydroxide": E(BMIM + ".[OH-]", "exact"),
    "4-(N-imidazolyl)butyric acid hydrobromide": E("OC(=O)CCCn1c[nH+]cc1.[Br-]", "exact"),
    # pyrazolium
    "1,2-dibenzyl-3,5-dimethylpyrazole bromide":
        E("Cc1cc(C)[n+](Cc2ccccc2)n1Cc1ccccc1.[Br-]", "exact"),
    "1,2-diethylpyrazolium iodide": E("CC[n+]1cccn1CC.[I-]", "exact"),
    "2-(3-aminopropyl)-1-ethyl-pyrazolium bromide": E("CCn1ccc[n+]1CCCN.[Br-]", "exact"),
    "N,N'-dipentylpyrazol-2-ium bromide": E("CCCCCn1ccc[n+]1CCCCC.[Br-]", "exact"),
    "1,5-dimethylpyrazole hydrobromide": E("Cc1cc[nH+]n1C.[Br-]", "exact"),
    "1-ethylpyrazole hydrobromide": E("CCn1ccc[nH+]1.[Br-]", "exact"),
})

# Third batch: remaining discrete, unambiguous ionic liquids / organometallic halides.
_NTF2 = "FC(F)(F)S(=O)(=O)[N-]S(=O)(=O)C(F)(F)F"
CATALYSTS.update({
    "niobium pentachloride":        E("[Nb+5].[Cl-].[Cl-].[Cl-].[Cl-].[Cl-]", "exact"),
    "tributyltin iodide":           E("CCCC[Sn](CCCC)(CCCC)I", "exact"),
    "dibutyl tin diiodide":         E("CCCC[Sn](I)(I)CCCC", "exact"),
    "bis(triphenylphosphoranylidene)ammonium iodide":
        E("c1ccccc1P(c1ccccc1)(c1ccccc1)=[N+]=P(c1ccccc1)(c1ccccc1)c1ccccc1.[I-]", "exact", "PPN iodide"),
    "N-(2-hydroxyethyl)-N,N-dimethyl-1-butanaminium bromide": E("CCCC[N+](C)(C)CCO.[Br-]", "exact"),
    "1-butyl-3-methylimidazolium trifluoromethanesulfonimide": E(BMIM + "." + _NTF2, "exact"),
    "1-n-butyl-3-methylimidazolium tetrachloroindate": E(BMIM + ".Cl[In-](Cl)(Cl)Cl", "exact"),
    "1-(2-hydroxyethyl)-3-butylimidazolium chloride": E("CCCCn1cc[n+](CCO)c1.[Cl-]", "exact"),
    "1-(2-hydroxyl-ethyl)-3-methylimidazolium bromide": E("OCCn1cc[n+](C)c1.[Br-]", "exact"),
    "1-methyl-3-(2-methylbenzyl)imidazolium chloride": E("Cn1cc[n+](Cc2ccccc2C)c1.[Cl-]", "exact"),
    "1-butyl-3-methyl-2-isopropylimidazolium bromide": E("CCCCn1cc[n+](C)c1C(C)C.[Br-]", "exact"),
    "1-ethyl-2-(2-hydroxyethyl)pyrazol-2-ium bromide": E("CCn1ccc[n+]1CCO.[Br-]", "exact"),
    "1,6-bis(3-methylimidazolium-1-yl)hexane dibromide":
        E("Cn1cc[n+](CCCCCC[n+]2ccn(C)c2)c1.[Br-].[Br-]", "exact"),
    "1,4-bis-(3-methyl-1H-imidazolium-1-yl)butanediiodide":
        E("Cn1cc[n+](CCCC[n+]2ccn(C)c2)c1.[I-].[I-]", "exact"),
})

# Fourth batch: discrete organic / onium species whose structure follows unambiguously from the
# Reaxys name (names kept verbatim, including the source's typos, so lookup stays exact).
# Left out on purpose: carbenes, biguanides, N-aryl-vs-N-alkyl ambiguous pyridiniums,
# zwitterion-vs-salt ambiguous amino acids, mixtures written with '·'.
_IPR = "CC(C)c1cccc(C(C)C)c1"      # written so that its LAST atom is the ring carbon between both iPr groups
_DIPP = "c2c(C(C)C)cccc2C(C)C"     # 2,6-diisopropylphenyl written so that its FIRST atom is the attachment point
_DBU_H = "C1CCC2=[NH+]CCCN2CC1"
CATALYSTS.update({
    "1,8-diazabicyclo[5.4.0]-7-undecene hydroiodide":  E(_DBU_H + ".[I-]", "exact", "DBU-H+ iodide"),
    "1,8-diazabicyclo[5.4.0]undec-7-ene hydrochloride": E(_DBU_H + ".[Cl-]", "exact", "DBU-H+ chloride"),
    "1,3-bis[2,6-diisopropylphenyl]imidazolium chloride":
        E(_IPR + "-n1cc[n+](-" + _DIPP + ")c1.[Cl-]", "exact", "IPr.HCl"),
    "1,3-bis(2,6-diisopropylphenyl)imidazolium-2-carboxylate":
        E(_IPR + "-n1cc[n+](-" + _DIPP + ")c1C([O-])=O", "exact", "IPr-CO2 zwitterion"),
    "1,3,4,6,7,8-hexahydro-2H-pyrimido[1,2-a]pyrimidine": E("C1CN=C2NCCCN2C1", "exact", "TBD, same structure as 'TBD'"),
    "2-hydroxymethyl-1-methyl-3-n-buthylimidazole bromide": E("CCCCn1cc[n+](C)c1CO.[Br-]", "exact"),
    "1-benzyl-1-methyl-2-pyridin-3-yl-pyrrolidinium bromide": E("C[N+]1(Cc2ccccc2)CCCC1c1cccnc1.[Br-]", "exact"),
    "(2-hydroxy-5-methylphenyl)triphenylphosphonium bromide":
        E("Cc1ccc(O)c([P+](c2ccccc2)(c2ccccc2)c2ccccc2)c1.[Br-]", "exact"),
    "4-pyridinylmethyltriphenylphosphonium chloride":
        E("c1ccc(cc1)[P+](Cc1ccncc1)(c1ccccc1)c1ccccc1.[Cl-]", "exact"),
    "N-dodecyl-N,N-dimethylammonioacetic acid bromide": E("CCCCCCCCCCCC[N+](C)(C)CC(=O)O.[Br-]", "exact"),
    "1,3-bis(3-(1,3-dioxoisoindolin-2-yl)propyl)-1H-imidazol-3-ium bromide":
        E("O=C1N(CCC[n+]2ccn(CCCN3C(=O)c4ccccc4C3=O)c2)C(=O)c2ccccc12.[Br-]", "exact"),
    "N,N'-bis(4-carboxyphenyl)ethylenediamine": E("OC(=O)c1ccc(NCCNc2ccc(C(O)=O)cc2)cc1", "exact"),
    "N,N-dibutylprolinium bromide": E("CCCC[N+]1(CCCC)CCCC1C(O)=O.[Br-]", "exact"),
    "diethylaminobis(dicyclohexylamino)cyclopropenium chloride":
        E("CCN(CC)C1=C(N(C2CCCCC2)C2CCCCC2)[C+]1N(C1CCCCC1)C1CCCCC1.[Cl-]", "exact"),
    "1-methyl-3-(2-methylbenzyl)imidazolium chloride": E("Cn1cc[n+](Cc2ccccc2C)c1.[Cl-]", "exact"),
    "1-glycidyl-butylimidazolum chloride": E("CCCCn1cc[n+](CC2CO2)c1.[Cl-]", "exact", "1-butyl-3-glycidylimidazolium"),
    "2,2'-(hexane-1,6-diyl)bis(1-methylpyrazolium) diiodide":
        E("Cn1ccc[n+]1CCCCCC[n+]1cccn1C.[I-].[I-]", "exact"),
    "1-butyl-4-aza-1-azoniabicyclo[2.2.2]octane bromide": E("CCCC[N+]12CCN(CC1)CC2.[Br-]", "exact"),
    "tetrabutylphosphonium pyridine-2-thiolate": E("CCCC[P+](CCCC)(CCCC)CCCC.[S-]c1ccccn1", "exact"),
    "bis(tetrabutylphosphonium)-5-aminoisophthalate":
        E("CCCC[P+](CCCC)(CCCC)CCCC.CCCC[P+](CCCC)(CCCC)CCCC.Nc1cc(C(=O)[O-])cc(C(=O)[O-])c1", "exact"),
    "[TBA]2[ZnBr4] complex": E(TBA + "." + TBA + ".Br[Zn-2](Br)(Br)Br", "exact"),
    "(2-hydroxyphenyl)diphenyl(propyl)phosphonium iodide":
        E("CCC[P+](c1ccccc1)(c1ccccc1)c1ccccc1O.[I-]", "exact"),
    "(2-hydroxy-4-methoxyphenyl)tris(4-methoxyphenyl)-phosphonium iodide":
        E("COc1ccc(cc1)[P+](c1ccc(OC)cc1)(c1ccc(OC)cc1)c1ccc(OC)cc1O.[I-]", "exact"),
    "1-[3-hydroxy-2,2-bis(hydroxymethyl)propyl]-1-methylpyrrolidin-1-ium chloride":
        E("C[N+]1(CC(CO)(CO)CO)CCCC1.[Cl-]", "exact"),
    "N,N,N-trimethyl-4-(2,2,2-trifluoroacetyl)benzeneammonium trifluoromethanesulfonate":
        E("C[N+](C)(C)c1ccc(cc1)C(=O)C(F)(F)F.[O-]S(=O)(=O)C(F)(F)F", "exact"),
})

# --------------------------------------------------------------------------
# Rescued from extraction_report.csv (names that are fully systematic).
# Each structure comes from OPSIN's parse of the full name, was re-parsed by
# RDKit, has net charge 0 and a formula equal to the one implied by the name.
# Not added on purpose: names with a carbene / heavy-element (Re) / ambiguous
# salt composition or protonation site, code names, and every metal complex.
# --------------------------------------------------------------------------
CATALYSTS.update({
    "2-((E)-((Z)-4-hydroxypent-3-en-2-ylidene)amino)phenol":
        E("C/C(O)=C/C(C)=N/c1ccccc1O", "exact", "name-literal enol-imine (PubChem lists the keto-enamine tautomer)"),
    "2-(3-aminopropyl)-1-ethyl-1H-pyrazol-2-ium bromide hydrobromide":
        E("CCn1ccc[n+]1CCC[NH3+].[Br-].[Br-]", "exact", "hydrobromide written as the ammonium bromide"),
    "2-(bis(5-(tert butyl)-2-hydroxybenzyl)amino)-N,N,N-trimethylethan-1-aminium iodide":
        E("CC(C)(C)c1ccc(O)c(CN(CC[N+](C)(C)C)Cc2cc(C(C)(C)C)ccc2O)c1.[I-]", "exact"),
    "N,N\u2019-dimethyl-N,N\u2019-bis(phenylpyridin-2-ylmethyl)cyclohexane-1,2-diamine":
        E("CN(C(c1ccccc1)c1ccccn1)C1CCCCC1N(C)C(c1ccccc1)c1ccccn1", "exact", "neutral ligand, stereo not stated"),
    "methyl 3\u03b1-acetoxy-12\u03b1,7\u03b1-diamino-5\u03b2-cholan-24-oate":
        E("COC(=O)CC[C@@H](C)[C@H]1CC[C@H]2[C@@H]3[C@H](N)C[C@@H]4C[C@H](OC(C)=O)CC[C@]4(C)[C@H]3C[C@H](N)[C@]12C",
          "exact"),
    "N1,N4-bis(bis(isopropylamino)methylene)benzene-1,4-diaminium diiodide":
        E("CC(C)NC(NC(C)C)=[NH+]c1ccc([NH+]=C(NC(C)C)NC(C)C)cc1.[I-].[I-]", "exact"),
    "2,2'-(2-hydroxypropane-1,3-diyl)bis(5-carboxy-1-methyl-1H-pyrazol-2-ium)dibromide":
        E("Cn1c(C(=O)O)cc[n+]1CC(O)C[n+]1ccc(C(=O)O)n1C.[Br-].[Br-]", "exact"),
    "4-(N-butylcarbamoyl)-1,3-bis-(2,6-diisopropylphenyl)-3H-1,2,3-triazolium chloride":
        E("CCCCNC(=O)c1c[n+](-c2c(C(C)C)cccc2C(C)C)nn1-c1c(C(C)C)cccc1C(C)C.[Cl-]", "exact"),
    "2,3,4,6,7,8,9,10-octahydropyrimido[1,2-a]azepin-1-ium 2-hydroxy-2-phenylacetate":
        E("C1CCC2=[NH+]CCCN2CC1.O=C([O-])C(O)c1ccccc1", "exact"),
    "1-ethyl-2-(2-hydroxyethyl)-3-methylpyrazol-2-ium bromide":
        E("CCn1ccc(C)[n+]1CCO.[Br-]", "exact"),
})

REGISTRY: Dict[str, Entry] = {}
for _d in (SUBSTRATES, PRODUCTS, SOLVENTS, CATALYSTS):
    for _k, _v in _d.items():
        if _k in REGISTRY and REGISTRY[_k] != _v:
            raise ValueError(f"conflicting registry entries for {_k!r}")
        REGISTRY[_k] = _v


def lookup(name) -> Optional[Entry]:
    """Exact lookup. NaN / blank -> None. Unknown name -> KeyError (no fuzzy match)."""
    if name is None or (isinstance(name, float) and name != name):
        return None
    key = str(name).strip()
    if not key or key.lower() == "nan":
        return None
    return REGISTRY[key]


def smiles_of(name) -> Optional[str]:
    """SMILES for a name, or None for blank / solvent-free / unresolved."""
    e = lookup(name)
    return e.smiles if e is not None else None
