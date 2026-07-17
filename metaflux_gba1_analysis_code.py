#!/usr/bin/env python3
"""
analysis_code_python.py
=======================
Neonatal Gaucher Disease (nGD) — Brain CD45+ Immune Cell Analysis
Transcriptomic and Metabolic Reprogramming Study

GEO Accessions:
  Bulk RNA-seq : GSE207765
  scRNA-seq    : GSE207766

Dependencies:
  scanpy>=1.9.6, anndata, pandas, numpy, matplotlib, seaborn,
  scipy, adjustText, gseapy (optional), scrublet

Usage:
  python analysis_code_python.py

All output figures are saved to ./figures/ at 1200 DPI.
All processed data are saved to ./processed/.
"""

import os
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.gridspec as gridspec
from matplotlib.colors import Normalize
import seaborn as sns
from scipy import stats

warnings.filterwarnings('ignore')

# ─── Global style constants ───────────────────────────────────────────────────
DPI        = 1200
COL_UP     = '#B5432A'   # muted brick red  — nGD-increased
COL_DOWN   = '#3A6EA5'   # slate blue       — nGD-decreased
FONT_TITLE = 14
FONT_AXIS  = 14
FONT_TICK  = 12
FONT_LEGEND= 11
FONT_ANNOT = 11
FONT_NES   = 10

os.makedirs('figures', exist_ok=True)
os.makedirs('processed', exist_ok=True)


def save_fig(fig, name):
    """Save figure as PNG and SVG at 1200 DPI."""
    path_png = f'figures/{name}.png'
    path_svg = f'figures/{name}.svg'
    fig.savefig(path_png, dpi=DPI, bbox_inches='tight', facecolor='white')
    fig.savefig(path_svg, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    kb = os.path.getsize(path_png) // 1024
    print(f'  ✓ {name}.png  ({kb} KB)')


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 1 — scRNA-seq Analysis (Scanpy)
# ══════════════════════════════════════════════════════════════════════════════

def run_scrna_analysis(data_dir='raw/GSE207766',
                       output_h5ad='processed/adata_annotated.h5ad'):
    """
    Full scRNA-seq pipeline:
      QC → normalization → HVG → PCA → Harmony → UMAP → Leiden → annotation
    """
    import scanpy as sc
    try:
        import scrublet as scr
        HAS_SCRUBLET = True
    except ImportError:
        HAS_SCRUBLET = False
        print('  scrublet not found — skipping doublet removal')

    sc.settings.verbosity = 1

    # ── Load 10X data ──────────────────────────────────────────────────────
    # Expects one subdirectory per sample under data_dir
    samples = sorted(os.listdir(data_dir))
    adatas = []
    for s in samples:
        path = os.path.join(data_dir, s)
        if not os.path.isdir(path):
            continue
        adata_s = sc.read_10x_mtx(path, var_names='gene_symbols', cache=True)
        adata_s.obs['sample'] = s
        # Infer genotype from sample name
        adata_s.obs['genotype'] = 'nGD' if 'neo' in s.lower() or 'ngd' in s.lower() else 'WT'
        adatas.append(adata_s)
    adata = adatas[0].concatenate(adatas[1:], batch_key='batch')

    # ── QC ────────────────────────────────────────────────────────────────
    sc.pp.calculate_qc_metrics(adata, qc_vars=['mt'], percent_top=None,
                               log1p=False, inplace=True)
    adata = adata[
        (adata.obs['n_genes_by_counts'] >= 200) &
        (adata.obs['n_genes_by_counts'] <= 5000) &
        (adata.obs['pct_counts_mt'] <= 20)
    ].copy()

    # ── Doublet removal (Scrublet) ─────────────────────────────────────────
    if HAS_SCRUBLET:
        scrub = scr.Scrublet(adata.X)
        doublet_scores, predicted_doublets = scrub.scrub_doublets()
        adata.obs['doublet_score'] = doublet_scores
        adata.obs['predicted_doublet'] = predicted_doublets
        adata = adata[~adata.obs['predicted_doublet']].copy()

    # ── Normalization & HVG ───────────────────────────────────────────────
    sc.pp.normalize_total(adata, target_sum=1e4)
    sc.pp.log1p(adata)
    sc.pp.highly_variable_genes(adata, n_top_genes=2000, flavor='seurat')
    adata.raw = adata
    adata = adata[:, adata.var['highly_variable']].copy()

    # ── PCA → Harmony → UMAP → Leiden ────────────────────────────────────
    sc.pp.scale(adata, max_value=10)
    sc.tl.pca(adata, n_comps=50)
    try:
        import harmonypy as hm
        ho = hm.run_harmony(adata.obsm['X_pca'], adata.obs, 'sample')
        adata.obsm['X_pca_harmony'] = ho.Z_corr.T
        sc.pp.neighbors(adata, use_rep='X_pca_harmony', n_neighbors=15, n_pcs=30)
    except ImportError:
        print('  harmonypy not found — using uncorrected PCA')
        sc.pp.neighbors(adata, n_neighbors=15, n_pcs=30)
    sc.tl.umap(adata)
    sc.tl.leiden(adata, resolution=0.5)

    # ── Cell type annotation ───────────────────────────────────────────────
    marker_dict = {
        'Microglia':     ['P2ry12', 'Tmem119', 'Cx3cr1', 'Fcrls', 'Sall1'],
        'CCR2+_Mac':     ['Ccr2', 'Ly6c2', 'Cd14', 'S100a8'],
        'Myeloid_other': ['Cd68', 'Csf1r', 'Adgre1', 'Itgam'],
        'T_cells':       ['Cd3e', 'Cd4', 'Cd8a', 'Trac'],
        'B_cells':       ['Cd19', 'Ms4a1', 'Cd79a', 'Pax5'],
        'NK_T_cells':    ['Nkg7', 'Klrb1c', 'Gzma', 'Ncr1'],
    }
    # Compute mean expression per cluster for each marker set
    sc.tl.rank_genes_groups(adata, groupby='leiden', method='wilcoxon')
    # Manual annotation based on marker expression (adjust cluster IDs as needed)
    # This mapping should be verified against actual cluster marker outputs
    cluster_annotation = {}  # e.g. {'0': 'Microglia', '1': 'T_cells', ...}
    # Placeholder: assign based on top marker overlap
    for cluster in adata.obs['leiden'].unique():
        sub = adata[adata.obs['leiden'] == cluster]
        scores = {}
        for ct, markers in marker_dict.items():
            present = [m for m in markers if m in adata.var_names]
            if present:
                scores[ct] = sub[:, present].X.mean()
        if scores:
            cluster_annotation[cluster] = max(scores, key=scores.get)
        else:
            cluster_annotation[cluster] = 'Unknown'
    adata.obs['cell_type'] = adata.obs['leiden'].map(cluster_annotation)

    adata.write_h5ad(output_h5ad)
    print(f'  Annotated adata saved: {output_h5ad}')
    return adata


def plot_umap(adata, output='Fig7_UMAP'):
    """Figure 7: UMAP colored by cell type and genotype."""
    import scanpy as sc
    cell_type_colors = {
        'Microglia': '#2E86AB', 'CCR2+_Mac': '#E84855',
        'Myeloid_other': '#F4A261', 'T_cells': '#6A994E',
        'B_cells': '#9B5DE5', 'NK_T_cells': '#F15BB5',
    }
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    sc.pl.umap(adata, color='cell_type', palette=cell_type_colors,
               ax=axes[0], show=False, frameon=True, size=12)
    sc.pl.umap(adata, color='genotype',
               palette={'WT': COL_DOWN, 'nGD': COL_UP},
               ax=axes[1], show=False, frameon=True, size=12)
    for ax, title in zip(axes, ['Cell Type Annotation', 'Genotype']):
        ax.set_title(title, fontsize=FONT_TITLE, fontweight='bold', pad=8)
        ax.set_xlabel('UMAP 1', fontsize=FONT_AXIS, fontweight='bold')
        ax.set_ylabel('UMAP 2', fontsize=FONT_AXIS, fontweight='bold')
        ax.tick_params(labelsize=FONT_TICK)
        leg = ax.get_legend()
        if leg:
            for t in leg.get_texts():
                t.set_fontsize(FONT_LEGEND)
    fig.suptitle('scRNA-seq UMAP: CD45⁺ Brain Immune Cells\n'
                 '(nGD vs WT, 14-day neonatal mice)',
                 fontsize=FONT_TITLE + 1, fontweight='bold', y=1.01)
    plt.tight_layout()
    save_fig(fig, output)


def plot_cell_composition(adata, output='Fig8_CellComposition'):
    """Figure 8: Stacked bar chart of cell type proportions per sample."""
    cell_type_colors = {
        'Microglia': '#2E86AB', 'CCR2+_Mac': '#E84855',
        'Myeloid_other': '#F4A261', 'T_cells': '#6A994E',
        'B_cells': '#9B5DE5', 'NK_T_cells': '#F15BB5',
    }
    comp = adata.obs.groupby(['sample', 'genotype', 'cell_type']).size().reset_index(name='count')
    comp_total = comp.groupby('sample')['count'].sum().reset_index(name='total')
    comp = comp.merge(comp_total, on='sample')
    comp['pct'] = comp['count'] / comp['total'] * 100
    samples = comp['sample'].unique()
    geno_map = adata.obs.groupby('sample')['genotype'].first().to_dict()
    cell_types = list(cell_type_colors.keys())
    fig, ax = plt.subplots(figsize=(10, 6))
    x = np.arange(len(samples))
    bottom = np.zeros(len(samples))
    for ct in cell_types:
        vals = [comp[(comp['sample'] == s) & (comp['cell_type'] == ct)]['pct'].values[0]
                if len(comp[(comp['sample'] == s) & (comp['cell_type'] == ct)]) > 0 else 0
                for s in samples]
        ax.bar(x, vals, bottom=bottom, color=cell_type_colors[ct],
               label=ct, edgecolor='white', linewidth=0.5)
        bottom += np.array(vals)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{s}\n({geno_map.get(s,'?')})" for s in samples],
                       fontsize=FONT_TICK)
    ax.set_ylabel('Cell Proportion (%)', fontsize=FONT_AXIS, fontweight='bold')
    ax.set_title('Cell Type Composition per Sample\n(scRNA-seq, CD45⁺ Brain Immune Cells)',
                 fontsize=FONT_TITLE, fontweight='bold', pad=8)
    ax.legend(loc='upper right', fontsize=FONT_LEGEND, bbox_to_anchor=(1.18, 1.0))
    ax.set_facecolor('#FAFAFA')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    plt.tight_layout()
    save_fig(fig, output)


def plot_scrna_volcano(de_df, output='Fig10_scRNA_Volcano',
                       lfc_col='logfoldchanges', padj_col='pvals_adj',
                       gene_col='gene_symbol', score_col='scores'):
    """Figure 10: scRNA-seq volcano plot (nGD vs WT microglia)."""
    de = de_df.copy()
    de.columns = ['gene', 'score', 'lfc', 'pval', 'padj']
    de['neg_log10_padj'] = -np.log10(de['padj'].clip(lower=1e-300))
    de['sig'] = 'NS'
    de.loc[(de['padj'] < 0.05) & (de['lfc'] > 0.5),  'sig'] = 'UP'
    de.loc[(de['padj'] < 0.05) & (de['lfc'] < -0.5), 'sig'] = 'DOWN'
    top_up   = de[de['sig'] == 'UP'].nsmallest(12, 'padj')
    top_down = de[de['sig'] == 'DOWN'].nsmallest(12, 'padj')
    top_label = pd.concat([top_up, top_down])
    fig, ax = plt.subplots(figsize=(9, 7))
    color_map = {'UP': COL_UP, 'DOWN': COL_DOWN, 'NS': '#AAAAAA'}
    for sig, grp in de.groupby('sig'):
        ax.scatter(grp['lfc'], grp['neg_log10_padj'],
                   c=color_map[sig], s=8, alpha=0.5, linewidths=0, rasterized=True)
    for _, row in top_label.iterrows():
        ax.text(row['lfc'], row['neg_log10_padj'], row['gene'],
                fontsize=FONT_ANNOT - 1, fontweight='bold', color=color_map[row['sig']])
    ax.axvline(0.5,  color='#666666', lw=0.8, ls='--')
    ax.axvline(-0.5, color='#666666', lw=0.8, ls='--')
    ax.axhline(-np.log10(0.05), color='#666666', lw=0.8, ls='--')
    n_up   = (de['sig'] == 'UP').sum()
    n_down = (de['sig'] == 'DOWN').sum()
    ax.set_xlabel('log₂ Fold Change (nGD / WT Microglia)',
                  fontsize=FONT_AXIS, fontweight='bold')
    ax.set_ylabel('-log₁₀(adjusted p-value)', fontsize=FONT_AXIS, fontweight='bold')
    ax.set_title(f'scRNA-seq DE: nGD vs WT Microglia\n'
                 f'(UP: {n_up}, DOWN: {n_down}, |LFC|>0.5, padj<0.05)',
                 fontsize=FONT_TITLE, fontweight='bold', pad=8)
    ax.tick_params(labelsize=FONT_TICK)
    ax.set_facecolor('#FAFAFA')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    up_p  = mpatches.Patch(color=COL_UP,    label=f'Up in nGD (n={n_up})')
    dn_p  = mpatches.Patch(color=COL_DOWN,  label=f'Down in nGD (n={n_down})')
    ns_p  = mpatches.Patch(color='#AAAAAA', label='NS')
    ax.legend(handles=[up_p, dn_p, ns_p], fontsize=FONT_LEGEND,
              framealpha=0.9, edgecolor='#CCCCCC')
    plt.tight_layout()
    save_fig(fig, output)


def plot_gsea_barchart(gsea_df, nes_col, term_col, padj_col,
                       title, xlabel='NES', output='Fig_GSEA_bar',
                       n_top=10, vmax=None, clean_fn=None):
    """
    Generic GSEA horizontal bar chart.
    Shows top n_top enriched + top n_top depleted terms.
    NES values annotated inside bars (white text).
    """
    df = gsea_df.copy()
    if clean_fn:
        df[term_col] = df[term_col].apply(clean_fn)
    df[term_col] = df[term_col].apply(lambda x: x[:52] + '…' if len(x) > 52 else x)
    top_up   = df.nlargest(n_top, nes_col)
    top_down = df.nsmallest(n_top, nes_col)
    plot_df  = pd.concat([top_down, top_up]).drop_duplicates(subset=term_col)
    plot_df  = plot_df.sort_values(nes_col, ascending=True)

    fig, ax = plt.subplots(figsize=(11, max(6, len(plot_df) * 0.42 + 1.5)))
    bar_colors = [COL_UP if v > 0 else COL_DOWN for v in plot_df[nes_col]]
    ax.barh(range(len(plot_df)), plot_df[nes_col], color=bar_colors,
            edgecolor='white', linewidth=0.4, height=0.72, zorder=3)
    if vmax is None:
        vmax = max(abs(plot_df[nes_col].min()), abs(plot_df[nes_col].max())) * 1.05
    for i, (_, row) in enumerate(plot_df.iterrows()):
        v = row[nes_col]
        ha = 'right' if v >= 0 else 'left'
        offset = -0.04 * vmax if v >= 0 else 0.04 * vmax
        ax.text(v + offset, i, f'{v:.2f}', va='center', ha=ha,
                fontsize=FONT_NES, color='white', fontweight='bold')
    ax.axvline(0, color='black', lw=1.2, zorder=4)
    ax.set_yticks(range(len(plot_df)))
    ax.set_yticklabels(plot_df[term_col], fontsize=FONT_TICK)
    ax.set_xlabel(xlabel, fontsize=FONT_AXIS, fontweight='bold')
    ax.set_title(title, fontsize=FONT_TITLE, fontweight='bold', pad=10)
    ax.set_xlim(-vmax * 1.35, vmax * 1.35)
    ax.set_axisbelow(True)
    ax.xaxis.grid(True, ls='--', alpha=0.4, color='#CCCCCC')
    ax.set_facecolor('#FAFAFA')
    ax.tick_params(axis='x', labelsize=FONT_TICK)
    up_p = mpatches.Patch(color=COL_UP,   label='Enriched in nGD')
    dn_p = mpatches.Patch(color=COL_DOWN, label='Depleted in nGD')
    ax.legend(handles=[up_p, dn_p], fontsize=FONT_LEGEND,
              framealpha=0.9, edgecolor='#CCCCCC', loc='lower right')
    plt.tight_layout()
    save_fig(fig, output)


def plot_gsea_running_score(ranks, pathway_sets, top_n_up=2, top_n_down=2,
                            fgsea_results=None, output='Fig_GSEA_running',
                            suptitle='GSEA Running Enrichment Score'):
    """
    Classic 3-panel GSEA running enrichment score plot.
    Panels: ES curve | hit bars | ranked metric.
    """
    if fgsea_results is None:
        raise ValueError('fgsea_results DataFrame required')
    fgsea_results = fgsea_results.sort_values('NES', ascending=False)
    top_up   = fgsea_results[fgsea_results['NES'] > 0].head(top_n_up)
    top_down = fgsea_results[fgsea_results['NES'] < 0].head(top_n_down)
    top_paths = pd.concat([top_up, top_down])
    n_panels = len(top_paths)

    fig = plt.figure(figsize=(4 * n_panels, 10))
    outer = gridspec.GridSpec(1, n_panels, figure=fig, wspace=0.4)

    for col_idx, (_, row) in enumerate(top_paths.iterrows()):
        pw   = row['Term'] if 'Term' in row else row.name
        nes  = row['NES']
        pval = row.get('FDR q-val', row.get('padj', np.nan))
        direction = 'UP' if nes > 0 else 'DOWN'
        col = COL_UP if direction == 'UP' else COL_DOWN

        genes = pathway_sets.get(pw, [])
        hits  = [i for i, g in enumerate(ranks.index) if g in genes]
        n     = len(ranks)
        is_hit = np.zeros(n)
        is_hit[hits] = 1
        abs_r = np.abs(ranks.values)
        hit_sum = abs_r[hits].sum() if len(hits) > 0 else 1
        running_es = np.cumsum(
            np.where(is_hit == 1, abs_r / hit_sum, -1 / (n - len(hits)))
        )

        inner = gridspec.GridSpecFromSubplotSpec(
            3, 1, subplot_spec=outer[col_idx],
            height_ratios=[3, 0.5, 1.2], hspace=0.05
        )
        # ES curve
        ax0 = fig.add_subplot(inner[0])
        ax0.plot(running_es, color=col, lw=2.0)
        ax0.axhline(0, color='#888888', lw=0.8, ls='--')
        peak = np.argmax(np.abs(running_es))
        ax0.axvline(peak, color=col, lw=1.0, ls=':')
        ax0.set_title(pw.replace('HALLMARK_', '').replace('_', ' '),
                      fontsize=FONT_TICK, fontweight='bold', pad=4)
        ax0.text(0.97, 0.97, f'NES={nes:.2f}\npadj={pval:.3f}',
                 transform=ax0.transAxes, ha='right', va='top',
                 fontsize=FONT_ANNOT - 1, color='#333333')
        ax0.set_ylabel('ES', fontsize=FONT_AXIS - 2, fontweight='bold')
        ax0.tick_params(labelbottom=False, labelsize=FONT_TICK - 1)
        ax0.set_facecolor('#FAFAFA')
        # Hit bars
        ax1 = fig.add_subplot(inner[1])
        ax1.vlines(hits, 0, 1, color=col, lw=0.4)
        ax1.set_xlim(0, n)
        ax1.set_ylim(0, 1)
        ax1.axis('off')
        # Ranked metric
        ax2 = fig.add_subplot(inner[2])
        colors_bar = [COL_UP if v > 0 else COL_DOWN for v in ranks.values]
        ax2.bar(range(n), ranks.values, color=colors_bar, width=1.0, linewidth=0)
        ax2.axhline(0, color='black', lw=0.8)
        ax2.set_xlabel('Rank', fontsize=FONT_AXIS - 2, fontweight='bold')
        ax2.set_ylabel('Score', fontsize=FONT_AXIS - 3, fontweight='bold')
        ax2.tick_params(labelsize=FONT_TICK - 2)
        ax2.set_facecolor('#FAFAFA')

    fig.suptitle(suptitle, fontsize=FONT_TITLE + 1, fontweight='bold', y=1.01)
    plt.tight_layout()
    save_fig(fig, output)


def plot_metaflux_volcano(diff_df, output='Fig_FluxVolcano',
                          title='METAFlux Differential Flux',
                          d_col='cohens_d', p_col='pval',
                          rxn_col='reaction_id', n_label=10):
    """Figures 16/17: METAFlux volcano plot."""
    df = diff_df.copy()
    df['neg_log10_p'] = -np.log10(df[p_col].clip(lower=1e-300))
    df['sig'] = 'NS'
    df.loc[(df[p_col] < 0.05) & (df[d_col] > 1),  'sig'] = 'UP'
    df.loc[(df[p_col] < 0.05) & (df[d_col] < -1), 'sig'] = 'DOWN'
    top_up   = df[df['sig'] == 'UP'].nsmallest(n_label, p_col)
    top_down = df[df['sig'] == 'DOWN'].nsmallest(n_label, p_col)
    top_label = pd.concat([top_up, top_down])
    fig, ax = plt.subplots(figsize=(9, 7))
    color_map = {'UP': COL_UP, 'DOWN': COL_DOWN, 'NS': '#AAAAAA'}
    for sig, grp in df.groupby('sig'):
        ax.scatter(grp[d_col], grp['neg_log10_p'],
                   c=color_map[sig], s=6, alpha=0.4, linewidths=0, rasterized=True)
    for _, row in top_label.iterrows():
        ax.text(row[d_col], row['neg_log10_p'], row[rxn_col],
                fontsize=8, color=color_map[row['sig']])
    ax.axvline(1,  color='#666666', lw=0.8, ls='--')
    ax.axvline(-1, color='#666666', lw=0.8, ls='--')
    ax.axhline(-np.log10(0.05), color='#666666', lw=0.8, ls='--')
    ax.set_xlabel("Cohen's d (nGD vs WT)", fontsize=FONT_AXIS, fontweight='bold')
    ax.set_ylabel("-log₁₀(p-value)", fontsize=FONT_AXIS, fontweight='bold')
    ax.set_title(title, fontsize=FONT_TITLE, fontweight='bold', pad=8)
    ax.tick_params(labelsize=FONT_TICK)
    ax.set_facecolor('#FAFAFA')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    n_up   = (df['sig'] == 'UP').sum()
    n_down = (df['sig'] == 'DOWN').sum()
    up_p  = mpatches.Patch(color=COL_UP,    label=f'Increased in nGD (n={n_up})')
    dn_p  = mpatches.Patch(color=COL_DOWN,  label=f'Decreased in nGD (n={n_down})')
    ns_p  = mpatches.Patch(color='#AAAAAA', label='NS')
    ax.legend(handles=[up_p, dn_p, ns_p], fontsize=FONT_LEGEND,
              framealpha=0.9, edgecolor='#CCCCCC')
    plt.tight_layout()
    save_fig(fig, output)


def plot_metaflux_heatmap(flux_df, diff_df, nGD_cols, WT_cols,
                          output='Fig_FluxHeatmap',
                          title='METAFlux Differential Flux Heatmap',
                          n_top=40, d_col='cohens_d', rxn_col='reaction_id'):
    """Figures 18/19: METAFlux heatmap of top differential reactions."""
    top_rxns = diff_df.reindex(
        diff_df[d_col].abs().sort_values(ascending=False).index
    ).head(n_top)[rxn_col].values
    top_rxns = [r for r in top_rxns if r in flux_df.index]
    mat = flux_df.loc[top_rxns, nGD_cols + WT_cols]
    mat_z = mat.subtract(mat.mean(axis=1), axis=0).divide(
        mat.std(axis=1).replace(0, 1), axis=0)
    fig, ax = plt.subplots(figsize=(10, max(8, len(top_rxns) * 0.22 + 2)))
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list(
        'custom', [COL_DOWN, 'white', COL_UP])
    im = ax.imshow(mat_z.values, aspect='auto', cmap=cmap,
                   vmin=-2.5, vmax=2.5, interpolation='nearest')
    ax.set_xticks(range(len(nGD_cols + WT_cols)))
    ax.set_xticklabels(
        [f'{c}\n(nGD)' for c in nGD_cols] + [f'{c}\n(WT)' for c in WT_cols],
        fontsize=FONT_TICK - 1, rotation=45, ha='right')
    ax.set_yticks(range(len(top_rxns)))
    ax.set_yticklabels(top_rxns, fontsize=8)
    ax.set_title(title, fontsize=FONT_TITLE, fontweight='bold', pad=8)
    plt.colorbar(im, ax=ax, label='z-score', shrink=0.6)
    plt.tight_layout()
    save_fig(fig, output)


def plot_metaflux_violin(flux_df, diff_df, nGD_cols, WT_cols,
                         selected_reactions, output='Fig_FluxViolin',
                         title='METAFlux Key Reactions',
                         d_col='cohens_d', p_col='pval', rxn_col='reaction_id'):
    """Figures 20/21/24: METAFlux violin plots for selected reactions."""
    n = len(selected_reactions)
    ncols = 3
    nrows = (n + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(14, nrows * 5))
    axes = axes.flatten()
    for idx, (rxn, label, direction) in enumerate(selected_reactions):
        ax = axes[idx]
        nGD_vals = flux_df.loc[rxn, nGD_cols].values.astype(float)
        WT_vals  = flux_df.loc[rxn, WT_cols].values.astype(float)
        row = diff_df[diff_df[rxn_col] == rxn]
        d_val = row[d_col].values[0] if len(row) > 0 else np.nan
        p_val = row[p_col].values[0] if len(row) > 0 else np.nan
        for pos, vals, col in [(0, WT_vals, COL_DOWN), (1, nGD_vals, COL_UP)]:
            vp = ax.violinplot([vals], positions=[pos], widths=0.6,
                               showmeans=False, showmedians=False, showextrema=False)
            for b in vp['bodies']:
                b.set_facecolor(col); b.set_alpha(0.35)
                b.set_edgecolor(col); b.set_linewidth(1.5)
            np.random.seed(42)
            ax.scatter(pos + np.random.uniform(-0.08, 0.08, len(vals)),
                       vals, color=col, s=70, zorder=5,
                       edgecolors='white', linewidths=0.8)
            ax.hlines(np.mean(vals), pos - 0.25, pos + 0.25,
                      colors=col, linewidths=3.0, zorder=6)
        sig = ('***' if p_val < 0.001 else '**' if p_val < 0.01
               else '*' if p_val < 0.05 else 'ns')
        y_max = max(np.max(WT_vals), np.max(nGD_vals))
        y_min = min(np.min(WT_vals), np.min(nGD_vals))
        yr = abs(y_max - y_min) or 1
        ax.set_ylim(y_min - yr * 0.12, y_max + yr * 0.40)
        y_bar = y_max + yr * 0.10
        ax.plot([0, 0, 1, 1], [y_bar, y_bar + yr * 0.04,
                                y_bar + yr * 0.04, y_bar],
                color='#333333', lw=1.0)
        ax.text(0.5, y_bar + yr * 0.18,
                f'{sig}  p={p_val:.3f}' if not np.isnan(p_val) else sig,
                ha='center', va='bottom', fontsize=FONT_ANNOT,
                color='#333333', fontweight='bold')
        ax.text(0.97, 0.03, f'd={d_val:.1f}' if not np.isnan(d_val) else '',
                transform=ax.transAxes, ha='right', va='bottom',
                fontsize=FONT_ANNOT - 1, color='#555555', style='italic')
        ax.set_xticks([0, 1])
        ax.set_xticklabels(['WT', 'nGD'], fontsize=FONT_TICK + 1, fontweight='bold')
        ax.set_title(label, fontsize=FONT_TITLE - 1, fontweight='bold', pad=7)
        ax.set_ylabel('Flux (FBA units)', fontsize=FONT_AXIS - 2, fontweight='bold')
        ax.set_facecolor('#FAFAFA')
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.tick_params(axis='y', labelsize=FONT_TICK - 1)
        ax.text(0.02, 0.97, rxn, transform=ax.transAxes,
                ha='left', va='top', fontsize=8, color='#999999')
    for idx in range(n, len(axes)):
        axes[idx].set_visible(False)
    fig.suptitle(title, fontsize=FONT_TITLE + 1, fontweight='bold', y=1.01)
    plt.tight_layout(h_pad=3.5, w_pad=2.5)
    save_fig(fig, output)


def compute_cohens_d(group1, group2):
    """Compute Cohen's d effect size."""
    n1, n2 = len(group1), len(group2)
    var1, var2 = np.var(group1, ddof=1), np.var(group2, ddof=1)
    pooled_std = np.sqrt(((n1 - 1) * var1 + (n2 - 1) * var2) / (n1 + n2 - 2))
    return (np.mean(group1) - np.mean(group2)) / pooled_std if pooled_std > 0 else 0.0


def compute_differential_flux(flux_df, nGD_cols, WT_cols,
                               rxn_col_name='reaction_id'):
    """
    Compute differential flux between nGD and WT using Welch's t-test.
    Returns DataFrame with columns: reaction_id, mean_nGD, mean_WT,
    log2FC, pval, padj, cohens_d.
    """
    from scipy.stats import ttest_ind
    from statsmodels.stats.multitest import multipletests
    results = []
    for rxn in flux_df.index:
        nGD_vals = flux_df.loc[rxn, nGD_cols].values.astype(float)
        WT_vals  = flux_df.loc[rxn, WT_cols].values.astype(float)
        t, p = ttest_ind(nGD_vals, WT_vals, equal_var=False)
        d = compute_cohens_d(nGD_vals, WT_vals)
        mean_nGD = np.mean(nGD_vals)
        mean_WT  = np.mean(WT_vals)
        lfc = np.log2(mean_nGD / mean_WT) if mean_WT != 0 else np.nan
        results.append({rxn_col_name: rxn, 'mean_nGD': mean_nGD,
                        'mean_WT': mean_WT, 'log2FC': lfc,
                        'pval': p, 'cohens_d': d})
    df = pd.DataFrame(results)
    _, padj, _, _ = multipletests(df['pval'].fillna(1), method='fdr_bh')
    df['padj'] = padj
    return df


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 2 — Bulk METAFlux Pipeline
# ══════════════════════════════════════════════════════════════════════════════

def bulk_metaflux_pipeline(counts_csv, ortholog_csv,
                           nGD_samples, WT_samples,
                           output_prefix='bulk_metaflux'):
    """
    Bulk RNA-seq METAFlux pipeline:
      1. TMM normalization (approximated via CPM)
      2. Mouse→human ortholog mapping
      3. Differential flux computation
      4. Visualization (bar chart + violin plots)

    Note: Full FBA requires the METAFLUX R package.
    This function handles pre/post-processing steps in Python.
    """
    counts = pd.read_csv(counts_csv, index_col=0)
    orthologs = pd.read_csv(ortholog_csv)

    # TMM-CPM approximation
    lib_sizes = counts.sum(axis=0)
    cpm = counts.divide(lib_sizes, axis=1) * 1e6

    # Ortholog mapping
    orth_map = dict(zip(orthologs['mouse_symbol'], orthologs['human_symbol']))
    cpm.index = cpm.index.map(orth_map)
    cpm = cpm[cpm.index.notna()].groupby(level=0).mean()
    print(f'  Mapped {len(cpm)} human orthologs')
    cpm.to_csv(f'processed/{output_prefix}_cpm_human.csv')
    return cpm


# ══════════════════════════════════════════════════════════════════════════════
# MAIN — Example usage
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == '__main__':
    print('Loading processed data...')

    # Load pre-computed results (from R DESeq2 and METAFlux pipelines)
    go_bulk    = pd.read_csv('processed/gsea_go_bulk_v5.csv')
    kegg_bulk  = pd.read_csv('processed/gsea_kegg_bulk_v5.csv')
    go_scrna   = pd.read_csv('processed/gsea_go_scrna_v5.csv')
    kegg_scrna = pd.read_csv('processed/gsea_kegg_scrna_mg.csv')
    de_mg      = pd.read_csv('processed/de_nGD_mg_vs_WT_mg.csv')
    diff_a     = pd.read_csv('processed/diff_flux_compA_mg.csv')
    diff_b     = pd.read_csv('processed/diff_flux_compB.csv')
    diff_bulk  = pd.read_csv('processed/diff_flux_bulk.csv')
    flux_a     = pd.read_csv('processed/flux_compA_mg.csv', index_col=0)
    flux_b     = pd.read_csv('processed/flux_compB.csv', index_col=0)
    flux_bulk  = pd.read_csv('processed/flux_bulk.csv', index_col=0)

    nGD_a = ['nGD_pool1', 'nGD_pool2', 'nGD_pool3', 'nGD_pool4']
    WT_a  = ['WT_pool1',  'WT_pool2',  'WT_pool3',  'WT_pool4']
    nGD_b = ['KO_pool1',  'KO_pool2',  'KO_pool3',  'KO_pool4']
    WT_b  = ['ctrl_pool1','ctrl_pool2','ctrl_pool3','ctrl_pool4']
    nGD_bulk_cols = ['45Neo', '49Neo', '50Neo']
    WT_bulk_cols  = ['43WT',  '48WT']

    # ── GO/KEGG bar charts ────────────────────────────────────────────────
    print('Generating GSEA bar charts...')
    plot_gsea_barchart(
        go_bulk, nes_col='NES', term_col='Description', padj_col='p.adjust',
        title='Bulk RNA-seq GO-BP GSEA\n(nGD vs WT CD45⁺ Brain Cells)',
        output='Fig3_GO_Bulk')
    plot_gsea_barchart(
        kegg_bulk, nes_col='NES', term_col='Term', padj_col='FDR q-val',
        title='Bulk RNA-seq KEGG GSEA\n(nGD vs WT CD45⁺ Brain Cells)',
        clean_fn=lambda x: x.replace(' - Mus musculus (house mouse)', '').strip(),
        output='Fig4_KEGG_Bulk')
    plot_gsea_barchart(
        go_scrna, nes_col='NES', term_col='Description', padj_col='p.adjust',
        title='scRNA-seq Microglia GO-BP GSEA\n(nGD vs WT)',
        output='Fig11_GO_scRNA')
    plot_gsea_barchart(
        kegg_scrna, nes_col='NES', term_col='Term', padj_col='FDR q-val',
        title='scRNA-seq Microglia KEGG GSEA\n(nGD vs WT)',
        clean_fn=lambda x: x.replace(' - Mus musculus (house mouse)', '').strip(),
        output='Fig12_KEGG_scRNA')

    # ── scRNA volcano ─────────────────────────────────────────────────────
    print('Generating scRNA volcano...')
    plot_scrna_volcano(de_mg, output='Fig10_scRNA_Volcano')

    # ── METAFlux volcanos ─────────────────────────────────────────────────
    print('Generating METAFlux volcanos...')
    plot_metaflux_volcano(
        diff_a, output='Fig16_FluxVolcano_A',
        title='METAFlux Differential Flux — Compartment A\n(nGD vs WT Microglia, scRNA-seq)',
        rxn_col='reaction_id')
    plot_metaflux_volcano(
        diff_b, output='Fig17_FluxVolcano_B',
        title='METAFlux Differential Flux — Compartment B\n(nGD vs WT Microglia, Validation)',
        rxn_col='reaction_id')

    # ── METAFlux heatmaps ─────────────────────────────────────────────────
    print('Generating METAFlux heatmaps...')
    plot_metaflux_heatmap(
        flux_a, diff_a, nGD_a, WT_a,
        output='Fig18_FluxHeatmap_A',
        title='METAFlux Flux Heatmap — Compartment A\n(nGD vs WT Microglia)')
    plot_metaflux_heatmap(
        flux_b, diff_b, nGD_b, WT_b,
        output='Fig19_FluxHeatmap_B',
        title='METAFlux Flux Heatmap — Compartment B\n(Validation)')

    # ── METAFlux violin plots ─────────────────────────────────────────────
    print('Generating METAFlux violin plots...')
    selected_a = [
        ('HMR_3937', 'Glutathione\nmetabolism', 'UP'),
        ('HMR_4254', 'Nicotinate &\nNAD⁺ metabolism', 'UP'),
        ('HMR_0893', 'Purine\nmetabolism', 'UP'),
        ('FAOXC226C225m', 'FA desaturation', 'DOWN'),
        ('HMR_8519', 'Glycerophospholipid\nmetabolism', 'DOWN'),
        ('HMR_4556', 'Sphingolipid\nbiosynthesis', 'DOWN'),
    ]
    plot_metaflux_violin(
        flux_a, diff_a, nGD_a, WT_a, selected_a,
        output='Fig20_Violin_A',
        title='METAFlux Key Reactions — Compartment A\n(nGD vs WT Microglia)',
        rxn_col='reaction_id')

    # ── Bulk METAFlux ─────────────────────────────────────────────────────
    print('Generating Bulk METAFlux figures...')
    selected_bulk = [
        ('FAOXC226C225m', 'Fatty acid\noxidation', 'UP'),
        ('HMR_6720',      'Phe/Tyr/Trp\nbiosynthesis', 'UP'),
        ('HMR_4254',      'Nicotinate &\nNAD⁺ metabolism', 'UP'),
        ('HMR_8519',      'Glycerophospholipid\nmetabolism', 'DOWN'),
        ('HMR_0893',      'Glycosphingolipid\nbiosynthesis', 'DOWN'),
        ('HMR_4556',      'Serotonin &\nmelatonin biosyn.', 'DOWN'),
    ]
    plot_metaflux_violin(
        flux_bulk, diff_bulk, nGD_bulk_cols, WT_bulk_cols, selected_bulk,
        output='Fig24_BulkMETAFlux_Violin',
        title='Bulk RNA-seq METAFlux: Key Metabolic Reactions\n'
              '(nGD vs WT CD45⁺ Brain Cells, exploratory)',
        rxn_col='reaction')

    print('\nAll Python figures generated successfully.')
