try:
    import mygene
except ImportError:
    mygene = None
import numpy as np
from scipy import io, sparse
import pandas as pd

mg = mygene.MyGeneInfo() if mygene is not None else None


def obtain_genenet(
    adata,
    dataset='pearson',
    species='human',
    path='',
    percentile=0,
    cut=0.5,
    mode='threshold',
    k_gene=6,
    seed=None,
    verbose=True,
):
    """
    Constructing Gene Networks from Gene Pools or Pearson Coefficients.

    Args:
        adata: anndata
            AnnData object of scanpy package.
        dataset: str, optional
            Choose a gene bank or Pearson. The default is 'pearson'.
        species: str, optional
            If selecting a gene pool, select a species. The default is 'human'.
        path: str, optional
            Gene pool pathway. The default is ''.
        percentile: int, optional
            Select the quantile to determine whether to use sparsity to find the threshold. The default is 0.
        cut: float, optional
            Correlation threshold when ``mode == 'threshold'``. The default is 0.5.
        mode: str, optional
            Gene network construction mode: ``'threshold'`` (default) or ``'knn'``
            (union of each gene's ``k_gene`` strongest positive Pearson neighbors).
        k_gene: int, optional
            Number of positive Pearson neighbors per gene when ``mode == 'knn'``. The default is 6.
        seed: int | None, optional
            Random seed for the deterministic 5,000-observation subsample when ``mode == 'knn'`` and ``N > 5000``.

    Returns:
        None
    """
    if mode not in ('threshold', 'knn'):
        raise ValueError(f"Unsupported gene graph mode {mode!r}. Choose from 'threshold' or 'knn'.")
    if dataset == 'COEXPEDIA':
        adata.var_names = [gene.upper() for gene in adata.var_names]
        gene_list = np.sort(adata.var_names)
        network = io.mmread(path + 'genenet/COEXPEDIA/coexpedia_network_' + species + '.mtx').toarray()
        netgene = np.load(path + 'genenet/COEXPEDIA/coexpedia_gene_names_' + species + '_symbol.npy')
        genes = [gene for gene in netgene]
        data_idtype = get_geneid_type(genes)
        if data_idtype != 'symbol':
            genes = id2symbol(genes, specise=species)
        else:
            genes = genes
        genes = [gene.upper() for gene in genes]
        result = pd.DataFrame(network, index=genes, columns=genes)
        common_genes = np.intersect1d(genes, gene_list)
        result = result.loc[common_genes, common_genes]

        net = result

        adata.uns['genenet_cutoff'] = genenet_cutoff(net)
        adata.uns['genenet'] = net

    elif dataset == 'pearson':
        if sparse.issparse(adata.X):
            X = adata.X.toarray()
        else:
            X = np.asarray(adata.X).copy()
        if mode == 'knn':
            if adata.shape[0] > 5000:
                rng = np.random.RandomState(0 if seed is None else int(seed))
                spot_choose = rng.choice(adata.shape[0], 5000, replace=False)
                for_gene_graph = np.array(X[spot_choose], dtype=np.float64, copy=True)
            else:
                for_gene_graph = np.array(X, dtype=np.float64, copy=True)
            for_gene_graph -= for_gene_graph.mean(axis=0, keepdims=True)
            norms = np.maximum(np.linalg.norm(for_gene_graph, axis=0, keepdims=True), 1e-12)
            for_gene_graph /= norms
            corr_vals = for_gene_graph.T @ for_gene_graph
            np.nan_to_num(corr_vals, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
            np.fill_diagonal(corr_vals, 0.0)
            n_genes = corr_vals.shape[0]
            if n_genes <= 1:
                edge_vals = np.zeros_like(corr_vals)
            else:
                k_eff = min(int(k_gene), max(1, n_genes - 1))
                neighbor = np.argsort(-corr_vals, axis=1, kind='stable')[:, :k_eff]
                source = np.repeat(np.arange(n_genes), k_eff)
                target_genes = neighbor.ravel()
                weights = np.maximum(corr_vals[source, target_genes], 0.0)
                edge = sparse.csr_matrix((weights, (source, target_genes)), shape=(n_genes, n_genes))
                edge = edge.maximum(edge.T)
                edge_vals = edge.toarray()
            adata.uns['genenet'] = pd.DataFrame(edge_vals, index=adata.var_names, columns=adata.var_names)
            if verbose:
                print('gene edges', int((edge_vals > 0).sum()), 'spots', adata.shape[0])
        else:
            df = pd.DataFrame(X, columns=adata.var_names)
            if adata.shape[0] > 5000:
                spot_choose = np.random.choice(list(range(adata.shape[0])), 5000, replace=False)
                net_choose = df.iloc[spot_choose, :]
                corr_vals = net_choose.corr(method='pearson').to_numpy(dtype=np.float64, copy=True)
            else:
                corr_vals = df.corr(method='pearson').to_numpy(dtype=np.float64, copy=True)
            np.nan_to_num(corr_vals, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
            np.fill_diagonal(corr_vals, 0.0)
            if percentile != 0:
                genenet_percentile = np.percentile(corr_vals.reshape(-1), percentile)
                corr_vals = np.where(corr_vals > genenet_percentile, corr_vals, 0.0)
            else:
                corr_vals = np.where(corr_vals >= cut, corr_vals, 0.0)
            adata.uns['genenet'] = pd.DataFrame(corr_vals, index=adata.var_names, columns=adata.var_names)
            if verbose:
                print('gene edges', int((corr_vals > 0).sum()), 'spots', adata.shape[0])

    # elif dataset == 'COXPRESdb':
    #     a = pd.read_csv('genenet/COXPRESdb/Hsa-m2.c4-0.expression.combat.txt', delimiter='\t')
    #     b = pd.read_csv('genenet/COXPRESdb/Hsa-m.c7-0.expression.combat.txt', delimiter='\t')
    #     for i in range(a.shape[0]):
    #         if a[i] == '':
    #             print(i)


def genenet_cutoff(net):
    max_value = net.max().max()
    net = net > 0
    net = net.astype(int)
    return net


def id2symbol(geneid, specise='human'):
    geneSyms = [get_gene(x) for x in
                mg.querymany(geneid, scopes=["ensemblgene", "entrezgene"], fields='symbol', species=specise)]
    return geneSyms


def get_geneid_type(genes):
    if genes[0][0:3] == 'ENS' or genes[0][0:3] == 'ens':
        return 'ensemble'
    if RepresentsInt(genes[0]):
        return 'entrez'
    return 'symbol'


def RepresentsInt(s):
    try:
        int(s)
        return True
    except ValueError:
        return False


def get_gene(x):
    if 'symbol' in x.keys():
        return x['symbol']
    return ''
