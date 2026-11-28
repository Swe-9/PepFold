"""Restrained energy minimisation ("relax") of a predicted structure with OpenMM.

Same idea as AlphaFold 2's Amber relax step: build a full-atom model (side chains from ideal templates, hydrogens),
then minimise the AMBER ff14SB energy in OBC2 implicit solvent while harmonic restraints hold every heavy atom
close to its starting position. Relax fixes local geometry (clashes, bond lengths, bad contacts); it does not
change the fold and does not make a prediction more accurate.

relax(pdb_text) -> dict with
  pdb                     relaxed full-atom PDB (hydrogens removed, original B-factors / pLDDT kept)
  energy_before/after     potential energy, kJ/mol (force field + solvent, restraints excluded)
  terms_before/after      per-force-group breakdown (bond, angle, torsion, nonbonded, solvation), kJ/mol
  heavy_rmsd / ca_rmsd    how far atoms moved, Å
  clashes_before/after    heavy-atom pairs overlapping > 0.4 Å (MolProbity-style, bonded/1-3 pairs excluded)
  iterations, runtime_s
"""

from __future__ import annotations

import io
import time

import numpy as np

RESTRAINT_K = 10.0  # kcal/mol/Å^2, as in AlphaFold's relax
TOLERANCE = 2.39  # kcal/mol (AlphaFold default), converted below
MAX_ITER = 0  # 0 = until converged

_VDW = {"C": 1.70, "N": 1.55, "O": 1.52, "S": 1.80}


def _clashes(positions_nm, topology):
    """Count heavy-atom pairs with van der Waals overlap > 0.4 Å, excluding atoms within 3 bonds."""
    atoms = [a for a in topology.atoms() if a.element is not None and a.element.symbol != "H"]
    idx = np.array([a.index for a in atoms])
    X = np.asarray([[p.x, p.y, p.z] for p in positions_nm])[idx] * 10.0
    rad = np.array([_VDW.get(a.element.symbol, 1.7) for a in atoms])
    # bond graph for exclusions (1-2, 1-3, 1-4)
    nbr = {i: set() for i in idx}
    for b in topology.bonds():
        i, j = b[0].index, b[1].index
        if i in nbr and j in nbr:
            nbr[i].add(j); nbr[j].add(i)
    pos = {k: n for n, k in enumerate(idx)}
    excl = set()
    for i in idx:
        reach = {i}
        frontier = {i}
        for _ in range(3):
            frontier = {n for f in frontier for n in nbr[f]} - reach
            reach |= frontier
        excl |= {(pos[i], pos[j]) for j in reach}
    D = np.linalg.norm(X[:, None] - X[None], axis=-1)
    ov = rad[:, None] + rad[None] - D
    cand = np.argwhere(np.triu(ov > 0.4, 1))
    return int(sum((int(a), int(b)) not in excl for a, b in cand))


def _energies(context, groups):
    from openmm import unit

    out = {}
    for name, g in groups.items():
        e = context.getState(getEnergy=True, groups={g}).getPotentialEnergy()
        out[name] = round(e.value_in_unit(unit.kilojoule_per_mole), 1)
    return out


def relax(pdb_text: str) -> dict:
    import openmm
    from openmm import app, unit
    from pdbfixer import PDBFixer

    t0 = time.time()
    bfac = {}
    for line in pdb_text.splitlines():
        if line.startswith("ATOM"):
            bfac.setdefault(int(line[22:26]), line[60:66])
    src = "\n".join(l for l in pdb_text.splitlines() if l.startswith(("ATOM", "TER", "END")))
    fx = PDBFixer(pdbfile=io.StringIO(src))
    fx.findMissingResidues()
    fx.missingResidues = {}
    fx.findMissingAtoms()
    fx.addMissingAtoms()
    fx.addMissingHydrogens(7.0)

    ff = app.ForceField("amber14-all.xml", "implicit/obc2.xml")
    system = ff.createSystem(fx.topology, nonbondedMethod=app.NoCutoff, constraints=app.HBonds)
    # force groups for the energy breakdown
    names = {"HarmonicBondForce": "bond", "HarmonicAngleForce": "angle", "PeriodicTorsionForce": "torsion",
             "NonbondedForce": "nonbonded", "GBSAOBCForce": "solvation", "CustomGBForce": "solvation",
             "CMAPTorsionForce": "torsion"}
    groups = {}
    for f in system.getForces():
        key = names.get(type(f).__name__)
        if key is None:
            continue
        g = groups.setdefault(key, len(groups))
        f.setForceGroup(g)
    phys_groups = set(groups.values())
    # heavy-atom positional restraints (own force group, excluded from reported energies)
    k = RESTRAINT_K * 4.184 * 100.0  # kcal/mol/Å^2 -> kJ/mol/nm^2
    rest = openmm.CustomExternalForce("0.5*k*((x-x0)^2+(y-y0)^2+(z-z0)^2)")
    rest.addGlobalParameter("k", k)
    for p in ("x0", "y0", "z0"):
        rest.addPerParticleParameter(p)
    pos0 = fx.positions
    for a in fx.topology.atoms():
        if a.element is not None and a.element.symbol != "H":
            p = pos0[a.index].value_in_unit(unit.nanometer)
            rest.addParticle(a.index, [p[0], p[1], p[2]])
    rest.setForceGroup(31)
    system.addForce(rest)

    integ = openmm.LangevinMiddleIntegrator(300 * unit.kelvin, 1 / unit.picosecond, 0.002 * unit.picoseconds)
    plat = openmm.Platform.getPlatformByName("CPU")
    ctx = openmm.Context(system, integ, plat, {"Threads": "2"})
    ctx.setPositions(pos0)

    def total():
        return round(ctx.getState(getEnergy=True, groups=phys_groups).getPotentialEnergy()
                     .value_in_unit(unit.kilojoule_per_mole), 1)

    e0, terms0 = total(), _energies(ctx, groups)
    clash0 = _clashes(pos0, fx.topology)
    openmm.LocalEnergyMinimizer.minimize(ctx, TOLERANCE * 4.184, MAX_ITER)
    st = ctx.getState(getPositions=True)
    pos1 = st.getPositions()
    e1, terms1 = total(), _energies(ctx, groups)
    clash1 = _clashes(pos1, fx.topology)

    heavy = [a.index for a in fx.topology.atoms() if a.element is not None and a.element.symbol != "H"]
    ca = [a.index for a in fx.topology.atoms() if a.name == "CA"]
    P0 = np.asarray(pos0.value_in_unit(unit.nanometer)) * 10
    P1 = np.asarray(pos1.value_in_unit(unit.nanometer)) * 10
    rmsd = lambda ix: round(float(np.sqrt(((P1[ix] - P0[ix]) ** 2).sum(1).mean())), 3)

    # write without hydrogens, restore B-factors (pLDDT)
    keep = [a for a in fx.topology.atoms() if a.element is None or a.element.symbol != "H"]
    mod = app.Modeller(fx.topology, pos1)
    mod.delete([a for a in mod.topology.atoms() if a.element is not None and a.element.symbol == "H"])
    out = io.StringIO()
    app.PDBFile.writeFile(mod.topology, mod.positions, out, keepIds=True)
    lines = []
    for l in out.getvalue().splitlines():
        if l.startswith("ATOM"):
            l = f"{l[:60]}{bfac.get(int(l[22:26]), '  0.00')}{l[66:]}"
        if l.startswith(("ATOM", "TER", "END")):
            lines.append(l)
    return {
        "pdb": "\n".join(lines) + "\n",
        "energy_before": e0, "energy_after": e1,
        "terms_before": terms0, "terms_after": terms1,
        "heavy_rmsd": rmsd(heavy), "ca_rmsd": rmsd(ca),
        "clashes_before": clash0, "clashes_after": clash1,
        "n_atoms": len(keep), "force_field": "AMBER ff14SB + OBC2 implicit solvent",
        "restraint": f"{RESTRAINT_K:g} kcal/mol/Å² on heavy atoms",
        "runtime_s": round(time.time() - t0, 1),
    }
