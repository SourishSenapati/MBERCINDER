import json
from pathlib import Path
import sys
sys.path.insert(0, 'd:/CompeteEnginner/Alchemistry_2027/src')
from finalize_rbfe_submissions import load_merged_edges, solve_mle_and_cycles

edges_dir = Path('d:/CompeteEnginner/Alchemistry_2027/results/rbfe_edges')
rev_dir = Path('d:/CompeteEnginner/Alchemistry_2027/results/rbfe_wave2_reverse')
hrex_dir = Path('d:/CompeteEnginner/Alchemistry_2027/results/rbfe_hrex_rest2')
ff2_dir = Path('d:/CompeteEnginner/Alchemistry_2027/results/rbfe_wave3_ff19sb_opc')
nnp_dir = Path('d:/CompeteEnginner/Alchemistry_2027/results/nnp_snapshots')

base_files = list(edges_dir.glob('RBFE_*.json'))
rev_files = list(rev_dir.glob('*.json'))
hrex_files = list(hrex_dir.glob('*.json'))
ff2_files = list(ff2_dir.glob('*.json'))
nnp_files = list(nnp_dir.glob('*.npz'))

merged_w2 = load_merged_edges(edges_dir, rep2_dir=rev_dir)

all_nodes = set()
for e in merged_w2:
    all_nodes.add(e['node_a'])
    all_nodes.add(e['node_b'])
nodes = sorted(list(all_nodes))

mle_dg, residuals, diag = solve_mle_and_cycles(nodes, merged_w2)

print(f"--- LIVE MULTI-WAVE AUDIT ---")
print(f"Wave 1 (Base ff14SB): {len(base_files)}")
print(f"Wave 2 (Reverse B->A): {len(rev_files)}")
print(f"Wave 2B (REST2 HREX 520K): {len(hrex_files)}")
print(f"Wave 3 (Dual-GPU ff19SB/OPC): {len(ff2_files)}")
print(f"Wave 4 (Active-Site Snapshots): {len(nnp_files)}")
print(f"Total Unique Nodes: {len(nodes)}")
print(f"Total Output Edges Completed: {len(base_files) + len(rev_files) + len(hrex_files) + len(ff2_files)}")
print(f"Cycle Closure RMSE: {diag['cycle_closure_rmse_kcal']:.4f} kcal/mol")
print(f"Cycle Closure MAE: {diag['cycle_closure_mae_kcal']:.4f} kcal/mol")
print(f"Reduced Chi2: {diag['reduced_chi2']:.4f}")
print(f"Birge Factor: {diag['birge_factor']:.4f}")
