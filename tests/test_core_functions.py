import re
import sys
from pathlib import Path
import subprocess
import pytest
import networkx as nx
import networkx.algorithms.isomorphism as iso
import pandas as pd
import numpy as np
import xgboost as xgb
import sys, os, re, base64
os.environ.setdefault("LOKY_MAX_CPU_COUNT", "1")  # joblib's physical-core probe shells out to a tool Windows no longer ships; nothing here needs more than one worker
import shutil
import torch
import torch.nn as nn
from glycorender import svgdraw as draw
import warnings
from huggingface_hub.errors import LocalEntryNotFoundError, HfHubHTTPError
import importlib
from unittest.mock import Mock, patch, MagicMock, mock_open
from torch_geometric.data import Data
from collections import Counter
from contextlib import contextmanager
import random
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader
from glycowork.glycan_data.data_entry import check_presence, read_glycoproteomics, read_glycomics, read_abundances
from glycowork.motif.query import get_insight
from glycowork.motif.tokenization import (composition_database,
    constrain_prot, prot_to_coded, string_to_labels, pad_sequence, mz_to_composition,
    get_core, get_modification, get_stem_lib, stemify_glycan, mask_rare_glycoletters,
    glycan_to_composition, calculate_adduct_mass, structure_to_basic, map_to_basic,
    compositions_to_structures, match_composition_relaxed, stemify_dataset, composition_to_mass, resolve_sialic_linkages, sialic_linkage_splits,
    condense_composition_matching, get_unique_topologies, mz_to_structures, glycan_to_mass,
    get_random_glycan, get_ion_mzs, PROTON_MASS, mass_dict, get_formula,
)
from glycowork.motif.processing import (
    min_process_glycans, get_lib, expand_lib, get_possible_linkages, looks_like_linearcode,
    get_possible_monosaccharides, de_wildcard_glycoletter, canonicalize_iupac, looks_like_oxford,
    glycoct_to_iupac, glycoctxml_to_iupac, wurcs_to_iupac, oxford_to_iupac, glytoucan_to_glycan,
    canonicalize_composition, parse_glycoform, glycoworkbench_to_iupac, pglyco_to_iupac, strucgp_to_iupac,
    presence_to_matrix, process_for_glycoshift, linearcode_to_iupac, iupac_extended_to_condensed,
    in_lib, get_class, enforce_class, equal_repeats, get_matching_indices, is_composition,
    bracket_removal, check_nomenclature, sanitize_iupac, IUPAC_to_SMILES, get_mono, iupac_to_smiles,
    max_specify_glycan, parse_floating_bit, rescue_compositions, rescue_glycans, split_glycoform_id, glycan_to_oxford,
    glycan_to_glycam, glycan_to_iupac_extended, glycan_to_glycoct, glycan_to_wurcs, glycan_to_kcf, glycan_to_csdb, csdb_to_iupac, glycan_to_glycoworkbench,
    glycan_to_linearcode, OTHER_FORMS
)
from glycowork.motif.smiles import (SKELETONS, ALDITOLS, SUBSTITUENTS, ENANTIOMER, CERAMIDE, GlycanSMILESError, _alditol_from_last_carbon,
                                    glycan_to_smiles, glycan_to_molecule, smiles_to_iupac, looks_like_smiles,
                                    parse_smiles, _split_token, _anomeric_position)
from glycowork.glycan_data.loader import (
    unwrap, find_nth, find_nth_reverse, remove_unmatched_brackets, lib, HashableDict, df_species, share_neighbor,
    reindex, stringify_dict, replace_every_second, multireplace, count_nested_brackets, parse_lines, lectin_array_data_loader,
    strip_suffixes, build_custom_df, DataFrameSerializer, Hex, linkages, glycan_binding, glycomics_data_loader, df_glycan,
    GlycoList, GlycoDataFrame, NamedGroup, NamedGroups, glycoproteomics_data_loader, download_model, LazyLoader
)
from glycowork.glycan_data.stats import (
    cohen_d, mahalanobis_distance, variance_stabilization, shannon_diversity_index,
    simpson_diversity_index, get_equivalence_test, sequence_richness,
    hotellings_t2, omega_squared, anosim, alpha_biodiversity_stats, permanova_with_permutation, permanova_design,
    clr_transformation, alr_transformation, get_procrustes_scores, meta_analysis,
    get_additive_logratio_transformation, get_BF, get_alphaN, mahalanobis_variance,
    pi0_tst, TST_grouped_benjamini_hochberg, compare_inter_vs_intra_group,
    correct_multiple_testing, bh_adjust, partial_corr, estimate_technical_variance, MissForest, impute_and_normalize,
    impute_biosynthetic,
    variance_based_filtering, get_glycoform_diff,
    replace_outliers_winsorization, perform_tests_monte_carlo, hsic, pvca, cosinor_fit, spearman_exact_pvals, _studentized_range_sf, detection_test, _moderated_test, JTKTest
)
from glycowork.glycan_data.design import _parse_formula, _design_matrix, _hypothesis
from glycowork.motif.graph import (
    glycan_to_graph, glycan_to_nxGraph,
    compare_glycans, subgraph_isomorphism, generate_graph_features,
    graph_to_string, largest_subgraph, get_possible_topologies,
    deduplicate_glycans, try_string_conversion, resolve_anchor,
    subgraph_isomorphism_with_negation, categorical_node_match_wildcard,
    expand_termini_list, ensure_graph, possible_topology_check, _glycan_graph, _slim, glycan_to_glycangraph, GlycanGraph
)
from glycowork.motif.annotate import (
    annotate_glycan, annotate_dataset, get_molecular_properties, get_motif_dag, get_composition_dag, get_motif_atoms, get_composition_atoms,
    get_k_saccharides, get_terminal_structures, create_correlation_network,
    group_glycans_core, group_glycans_sia_fuc, group_glycans_N_glycan_type,
    Lectin, load_lectin_lib, create_lectin_and_motif_mappings, get_glycan_similarity,
    lectin_motif_scoring, deduplicate_motifs, quantify_motifs, quantify_dag_steps, get_size_branching_features,
    count_unique_subgraphs_of_size_k, annotate_glycan_topology_uncertainty, _motif_ambiguity, get_minimal_ksaccharide_ambiguity, _count_motifs
)
from glycowork.motif.regex import (preprocess_pattern, compile_component,
                  motif_to_regex, get_match,
                  get_match_batch, explain_match, compile_pattern
)
from glycowork.network.degradation import (digest_glycan, get_exoglycosidases)
from glycowork.motif.draw import (process_bonds, draw_hex, process_per_residue, process_per_linkage, col_dict_base,
                 add_colors_to_map, is_jupyter, draw_bracket,
                 display_svg_with_matplotlib, get_coordinates_and_labels, get_highlight_attribute, add_sugar, add_bond, draw_shape,
                 draw_chem2d, draw_chem3d, GlycoDraw, plot_glycans_excel, draw_glycans_in_sheet, add_svg_twins, annotate_figure, resolve_motif_name,
                 _spread_glycans, _figure_ink, subplots, plot_glycans_grid, _drawn_extent
)
from glycowork.motif.analysis import (preprocess_data, get_pvals_motifs, select_grouping, get_glycanova,
                                      get_differential_expression,
                                      get_biodiversity, get_time_series, get_SparCC, get_roc, get_ma, get_volcano,
                                      get_meta_analysis,
                                      get_representative_substructures, get_lectin_array, get_coverage, plot_embeddings,
                                      get_pval_distribution,
                                      characterize_monosaccharide, get_heatmap, get_distance_matrix, get_pca, get_pcoa,
                                      get_jtk, get_cosinor, multi_feature_scoring, get_glycoshift_per_site
                                      )
from glycowork.network.biosynthesis import (safe_compare, safe_index, create_neighbors, apply_constraints, _load_constraints,
                         find_diff, construct_network, prune_network, network_alignment, export_network,
                         extend_glycans, highlight_network, infer_roots, get_edge_weight_by_abundance,
                         find_diamonds, trace_diamonds, get_maximum_flow, get_reaction_flow, process_ptm, get_differential_biosynthesis,
                         deorphanize_edge_labels, infer_virtual_nodes, retrieve_inferred_nodes, monolink_to_glycoenzyme, infer_network,
                         choose_path, get_max_flow_path, edges_for_extension, choose_leaves_to_extend, evoprune_network, extend_network,
                         plot_network, add_high_man_removal, net_dic, find_ptm, get_biosynthetic_coherence, infer_network_root
)
import glycowork.network.evolution as evolution_module
from glycowork.network.evolution import (calculate_distance_matrix, distance_from_embeddings,
                      jaccard, distance_from_metric, check_conservation, get_communities, dendrogram_from_distance
)
from glycowork.ml.train_test_split import (seed_wildcard_hierarchy, hierarchy_filter,
                            general_split, prepare_multilabel
)
from glycowork.ml.processing import (augment_glycan, AugmentedGlycanDataset, iupac2mol, HeteroDataset,
                                     dataset_to_graphs, dataset_to_dataloader, split_data_to_train, hetero_collate,
                                     HeteroDataBatch
                                     )
from glycowork.ml.model_training import (EarlyStopping, sigmoid, disable_running_stats,
                          enable_running_stats, train_model, SAM, Poly1CrossEntropyLoss, training_setup,
                          train_ml_model, analyze_ml_model, get_mismatch, WarmupScheduler
)
from glycowork.ml.models import (SweetNet, NSequonPred, sigmoid_range, SigmoidRange, LectinOracle,
                          init_weights, prep_model, LectinOracle_flex
)
from glycowork.ml.inference import (SimpleDataset, sigmoid, glycans_to_emb, get_multi_pred, get_lectin_preds,
                          get_esmc_representations, get_Nsequon_preds, _clean_protein_sequences
)
device = "cpu"
if torch.cuda.is_available():
    device = "cuda:0"

@contextmanager
def suppress_pydot_warnings():
    """Context manager to suppress specific pydot-related deprecation warnings"""
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message="nx.nx_pydot.pydot_layout depends on the pydot package",
            category=DeprecationWarning
        )
        warnings.filterwarnings(
            "ignore",
            message="nx.nx_pydot.to_pydot depends on the pydot package",
            category=DeprecationWarning
        )
        yield


GLYCAN_TEST_CASES = [
    # linear glycans
    "Rha(a1-2)Glc(b1-2)GlcAOBut",
    "ManNAc1PP(a1-5)Ribf1N",
    "Glc3Me(b1-3)Xyl(b1-4)Qui",
    "D-Fuc2Me4NAc(a1-4)GlcA",
    "Man(b1-3)Man(b1-3)Ery-onic",
    "Man(b1-3)Glc(a1-4)Rha(a1-4)Man(b1-3)Glc(a1-4)D-Rha",
    "Rha(?1-?)Glc(?1-?)Glc(?1-?)Gal",
    "GlcA(b1-3)Gal(b1-3)GalNAc(b1-4)GlcNAc6P(b1-3)Man(b1-4)Glc",
    "Neu5Gc(a2-6)Glc(?1-?)Neu5Gc(a2-?)Glc",
    "Neu5Ac(b2-6)GalNAc",

    # single branching
    "Gal(a1-3)Gal(b1-4)GlcNAc(b1-3)[Gal(a1-3)Gal(b1-4)GlcNAc(b1-6)]Gal(b1-?)GlcNAc(b1-3)Gal(b1-4)Glc",
    "Glc(b1-2)[Glc(b1-3)]Gal",
    "Fuc(a1-3)[Fuc(b1-6)]GlcNAc1N",
    "Neu5Ac(a2-?)GalNAc(b1-4)GlcNAc(b1-2)Man(a1-?)[Man(a1-?)Man(a1-?)]Man(b1-4)GlcNAc(b1-4)GlcNAc",
    "GalNAc(a1-3)[Fuc(a1-2)]Gal(b1-4)Glc-ol",
    "QuiNAcOPGro(b1-3)[GlcNAcOAc(b1-2)]Gal(b1-3)GlcNAcOAc(b1-3)QuiNAcOPGro",
    "Neu5Ac(a2-?)GalNAc(b1-4)GlcNAc(b1-2)Man(a1-?)[Neu5Gc(a2-?)Gal(b1-4)GlcNAc(b1-2)Man(a1-?)]Man(b1-4)GlcNAc(b1-4)GlcNAc",
    "Glc(a1-2)[Glc(b1-6)]Glc(a1-3)Glc(b1-6)Glc",
    "Glc(a1-6)Glc(a1-6)[Glc(a1-2)]Glc",
    "Neu5Ac(a2-6)Gal(b1-4)GlcNAc(b1-2)Man(a1-6)[Man(a1-3)]Man(b1-4)GlcNAc(b1-4)GlcNAc",

    # multiple branching
    "GalNAc(?1-?)[Neu5Ac(a2-?)]Gal(b1-?)GlcNAc(b1-?)Man(a1-?)[Neu5Ac(a2-?)Gal(b1-?)GlcNAc(b1-?)Man(a1-?)]Man(b1-4)GlcNAc(b1-4)[Fuc(a1-?)]GlcNAc",
    "Gal(?1-?)[Fuc(?1-?)]Gal(b1-?)GlcNAc(b1-?)Man(a1-?)[GlcNAc(b1-?)Man(a1-?)]Man(b1-4)GlcNAc(b1-4)[Fuc(a1-?)]GlcNAc",
    "Glc(b1-3)[Glc(b1-3)[Glc(b1-6)Glc(b1-6)]Glc(b1-6)]Glc(b1-6)Glc",
    "Neu5Gc(a2-?)Gal(b1-4)GlcNAc(b1-2)[Neu5Gc(a2-?)Gal(b1-4)GlcNAc(b1-4)]Man(a1-3)[Neu5Ac(a2-?)Gal(b1-4)GlcNAc(b1-2)[Neu5Ac(a2-?)Gal(b1-4)GlcNAc(b1-6)]Man(a1-6)]Man(b1-4)GlcNAc(b1-4)GlcNAc",
    "Man(a1-3)[Gal3Me(b1-6)Gal3Me(b1-3)[Gal3Me(b1-6)]GlcNAc(b1-4)GlcNAc(b1-2)Man(a1-6)][Xyl(b1-2)]Man(b1-4)GlcNAc(b1-4)[Fuc(a1-6)]GlcNAc",
    "Neu5Ac(a2-?)Hex(?1-?)HexNAc(?1-?)Hex(?1-?)[Neu5Ac(a2-?)Hex(?1-?)HexNAc(?1-?)Hex(?1-?)]Hex(?1-?)HexNAc(?1-?)[Fuc(a1-?)]HexNAc",
    "Neu5Ac(a2-?)Gal(b1-4)[Fuc(a1-3)]GlcNAc(b1-3)Gal(b1-4)GlcNAc(b1-2)[Neu5Ac(a2-?)Gal(b1-4)GlcNAc(b1-3)Gal(b1-4)GlcNAc(b1-4)]Man(a1-3)[Man(a1-3)[Man(a1-6)]Man(a1-6)]Man(b1-4)GlcNAc(b1-4)GlcNAc",
    "Fuc(a1-2)[GalNAc(a1-3)]Gal(b1-4)[Fuc(a1-3)]GlcNAc(b1-3)Gal(b1-4)GlcNAc(b1-3)Gal(b1-4)Glc",
    "Gal(b1-4)GlcNAc(b1-2)[Gal(b1-4)GlcNAc(b1-6)]Man(a1-6)[Gal(b1-4)GlcNAc(b1-2)Man(a1-3)]Man",
    "GlcA(b1-2)Man(a1-4)[Araf(a1-3)]GlcA(b1-2)[Araf(a1-3)]Man(a1-4)GlcA",

    # double branching
    "Man(a1-3)[Man(a1-6)][Xylf(?1-?)]Man(b1-4)GlcNAc(b1-4)GlcNAc",
    "GlcNAc(b1-2)Man(a1-3)[GlcNAc(b1-4)][GlcNAc(b1-2)Man(a1-6)]Man",
    "HexOMe(?1-?)[HexOMe(?1-?)]HexOMe(?1-?)[HexOMe(?1-?)]GalNAc(b1-4)GlcNAc(b1-2)Man(a1-3)[Xyl(b1-2)][Man(a1-6)]Man(b1-4)GlcNAc(b1-4)[Fuc(a1-6)]GlcNAc",
    "Neu5Ac(a2-8)Neu5Ac(a2-?)Gal(b1-4)[Fuc(a1-3)]GlcNAc(b1-2)Man(a1-3)[GlcNAc(b1-4)][GlcNAc(b1-2)Man(a1-6)]Man(b1-4)GlcNAc(b1-4)[Fuc(a1-6)]GlcNAc",
    "Neu5Ac(a2-?)Gal(b1-?)GlcNAc(b1-2)[Neu5Ac(a2-?)Gal(b1-?)GlcNAc(b1-4)]Man(a1-3)[Neu5Ac(a2-?)Gal(b1-?)GlcNAc(b1-2)Man(a1-6)][GlcNAc(b1-4)]Man(b1-4)GlcNAc(b1-4)GlcNAc",
    "Gal3Me(b1-6)Gal3Me(b1-3)[Gal3Me(b1-6)]GalNAc(b1-4)GlcNAc(b1-2)Man(a1-6)[Xyl(b1-2)][Man(a1-3)]Man(b1-4)GlcNAc(b1-4)[Fuc(a1-6)]GlcNAc",
    "Gal(b1-4)[Fuc(a1-3)]GlcNAc(b1-2)[GlcNAc(b1-4)]Man(a1-3)[Gal(b1-4)GlcNAc(b1-2)[Fuc(a1-3)[Gal(b1-4)]GlcNAc(b1-6)]Man(a1-6)][GlcNAc(b1-4)]Man(b1-4)GlcNAc(b1-4)[Fuc(a1-6)]GlcNAc",
    "Neu5Gc(a2-?)Gal(b1-4)GlcNAc(b1-2)[Gal(b1-4)GlcNAc(b1-4)]Man(a1-3)[GlcNAc(b1-4)][Gal(b1-4)GlcNAc(b1-3)Gal(b1-4)GlcNAc(b1-2)[Gal(b1-4)GlcNAc(b1-6)]Man(a1-6)]Man(b1-4)GlcNAc(b1-4)[Fuc(a1-6)]GlcNAc",
    "Neu5Ac(a2-?)Neu5Ac(a2-?)Gal(b1-?)GlcNAc(b1-?)Gal(b1-?)GlcNAc(b1-?)[Neu5Gc(a2-?)Gal(b1-?)[Fuc(a1-?)]GlcNAc(b1-?)Gal(b1-?)GlcNAc(b1-?)]Man(a1-?)[Man(a1-?)[Man(a1-?)]Man(a1-?)][GlcNAc(b1-4)]Man(b1-4)GlcNAc(b1-4)GlcNAc",
    "Neu5Ac(a2-3)Gal(b1-4)GlcNAc(b1-2)[Neu5Ac(a2-3)Gal(b1-4)GlcNAc(b1-4)]Man(a1-3)[GlcNAc(b1-4)][Neu5Ac(a2-3)Gal(b1-4)GlcNAc(b1-2)[Neu5Ac(a2-3)Gal(b1-4)GlcNAc(b1-6)]Man(a1-6)]Man(b1-4)GlcNAc(b1-4)GlcNAc",

    # nested branching
    "Glc(a1-3)Man(a1-2)Man(a1-2)Man(a1-3)[Man(a1-3)[Man(a1-2)Man(a1-6)]Man(a1-6)]Man(b1-4)GlcNAc-ol",
    "Man(a1-?)Man(a1-3)[Man(a1-2)Man(a1-3)[Man(a1-2)Man(a1-6)]Man(a1-6)]Man(b1-4)GlcNAc-ol",
    "Gal(?1-?)Gal(b1-?)GlcNAc(?1-?)[Fuc(a1-?)[Gal(b1-?)]GlcNAc(b1-?)]Man(a1-?)[Fuc(a1-?)[Gal(b1-?)]GlcNAc(b1-?)[Fuc(a1-?)[Gal(b1-?)]GlcNAc(b1-?)]Man(a1-?)][GlcNAc(b1-4)]Man(b1-4)GlcNAc(b1-4)[Fuc(a1-?)]GlcNAc",
    "Gal(b1-4)GlcNAc(b1-3)Gal(b1-4)GlcNAc(b1-2)Man(a1-6)[Gal(b1-4)GlcNAc(b1-2)[Gal(b1-4)GlcNAc(b1-4)]Man(a1-3)]Man(b1-4)GlcNAc",
    "Man(a1-2)Man6P(a1-2)Man(a1-3)[Man(a1-2)Man(a1-3)[Man(a1-2)Man(a1-6)]Man(a1-6)]Man(b1-4)GlcNAc",
    "Neu5Ac(a2-6)Gal(b1-4)GlcNAc(b1-2)[Gal(b1-3)[Neu5Ac(a2-6)]GlcNAc(b1-4)]Man(a1-3)[Neu5Ac(a2-6)Gal(b1-4)GlcNAc(b1-2)Man(a1-6)]Man",
    "Gal(b1-3)Gal(b1-4)GlcNAc(b1-2)Man(a1-3)[Gal(b1-3)Gal(b1-4)GlcNAc(b1-2)[Gal(b1-3)Gal(b1-4)GlcNAc(b1-4)]Man(a1-6)]Man(b1-4)GlcNAc(b1-4)[Fuc(a1-6)]GlcNAc",
    "Neu5Ac(a2-?)Gal(b1-3)[Neu5Ac(a2-?)Gal(b1-?)[Fuc(a1-?)]GlcNAc(b1-6)]GalNAc",
    "Neu5Ac(a2-3)Gal(b1-4)GlcNAc(b1-2)Man(a1-3)[Gal(b1-4)Gal(b1-4)[Fuc(a1-3)]GlcNAc(b1-2)Man(a1-6)][GlcNAc(b1-4)]Man(b1-4)GlcNAc(b1-4)[Fuc(a1-6)]GlcNAc",
    "Gal(b1-4)GlcNAc(b1-2)Man(a1-3)[Gal(b1-4)GlcNAc(b1-3)[Gal(b1-4)GlcNAc(b1-6)]Man(a1-6)]Man(b1-4)GlcNAc(b1-4)GlcNAc",

    # floating elements
    "{Fuc(a1-?)}Neu5Ac(a2-?)Gal(b1-4)GlcNAc(b1-2)Man(a1-?)[Gal(b1-4)GlcNAc(b1-2)Man(a1-?)]Man(b1-4)GlcNAc(b1-4)[Fuc(a1-6)]GlcNAc",
    "{Fuc(a1-?)}Gal(b1-4)GlcNAc(b1-2)Man(a1-3)[Gal(b1-4)GlcNAc(b1-2)Man(a1-6)][GlcNAc(b1-4)]Man(b1-4)GlcNAc(b1-4)[Fuc(a1-6)]GlcNAc",
    "{Gal(b1-4)GlcNAc(b1-?)}{Neu5Ac(a2-?)}{Neu5Ac(a2-?)}Gal(b1-4)GlcNAc(b1-2)[Gal(b1-4)GlcNAc(b1-?)]Man(a1-?)[Gal(b1-4)GlcNAc(b1-2)Man(a1-?)]Man(b1-4)GlcNAc(b1-4)[Fuc(a1-6)]GlcNAc",
    "{Neu5Ac(a2-?)}Gal(b1-4)GlcNAc(b1-2)Man(a1-3)[Fuc(a1-3)[Gal(b1-4)]GlcNAc(b1-2)Man(a1-6)]Man(b1-4)GlcNAc(b1-4)[Fuc(a1-6)]GlcNAc",
    "{Fuc(a1-2)}Gal(b1-4)[Neu5Ac(a2-6)]GlcNAc(b1-?)[Gal(b1-4)GlcNAc(b1-?)]Gal(b1-4)Glc-ol",
    "{Neu5Ac(a2-?)}{Neu5Ac(a2-?)}Gal(b1-?)GlcNAc(b1-2)[Gal(b1-?)GlcNAc(b1-4)]Man(a1-3)[Gal(b1-?)GlcNAc(b1-2)[Gal(b1-?)GlcNAc(b1-6)]Man(a1-6)]Man(b1-4)GlcNAc(b1-4)GlcNAc",
    "{Fuc(a1-?)}Neu5Ac(a2-?)Gal(b1-?)GlcNAc(b1-3)Gal(b1-4)GlcNAc(b1-?)[Neu5Ac(a2-?)Gal(b1-4)GlcNAc(b1-?)]Man(a1-?)[Neu5Ac(a2-?)Gal(b1-4)GlcNAc(b1-2)[Neu5Ac(a2-?)Gal(b1-4)GlcNAc(b1-?)]Man(a1-?)]Man(b1-4)GlcNAc(b1-4)[Fuc(a1-6)]GlcNAc",
    "{Fuc(a1-?)}{GlcNAc(b1-?)}{Hex(?1-?)}{Neu5Gc(a2-?)}GlcNAc(b1-2)Man(a1-3)[Man(a1-3)[Man(a1-6)]Man(a1-6)]Man(b1-4)GlcNAc(b1-4)[Fuc(a1-6)]GlcNAc",
    "{Neu5Ac(a2-?)}Gal(b1-?)GlcNAc(b1-2)[Gal(b1-?)GlcNAc(b1-4)]Man(a1-3)[Gal(b1-?)GlcNAc(b1-2)Man(a1-6)][GlcNAc(b1-4)]Man(b1-4)GlcNAc(b1-4)GlcNAc",
    "{Fuc(a1-?)}{Neu5Ac(a2-?)}Gal(b1-4)GlcNAc(b1-2)[Gal(b1-4)GlcNAc(b1-4)]Man(a1-3)[Gal(b1-4)GlcNAc(b1-2)[Gal(b1-4)GlcNAc(b1-6)]Man(a1-6)]Man(b1-4)GlcNAc(b1-4)[Fuc(a1-6)]GlcNAc",
]


def test_torch_import_error():
    # Store original module states
    original_processing = sys.modules.get('glycowork.ml.processing')
    original_models = sys.modules.get('glycowork.ml.models')
    original_inference = sys.modules.get('glycowork.ml.inference')
    original_model_training = sys.modules.get('glycowork.ml.model_training')
    try:
        # Remove modules if they exist
        if 'glycowork.ml.processing' in sys.modules:
            del sys.modules['glycowork.ml.processing']
        if 'glycowork.ml.models' in sys.modules:
            del sys.modules['glycowork.ml.models']
        if 'glycowork.ml.inference' in sys.modules:
            del sys.modules['glycowork.ml.inference']
        if 'glycowork.ml.model_training' in sys.modules:
            del sys.modules['glycowork.ml.model_training']
        # Patch the imports to fail
        with patch.dict('sys.modules', {'torch': None, 'torch_geometric': None, 'torch_geometric.loader': None, 'torch_geometric.utils': None, 'torch_geometric.utils.convert': None}):
            with pytest.raises(ImportError, match="torch or torch_geometric missing"):
                importlib.import_module('glycowork.ml.processing')
            with pytest.raises(ImportError, match="torch or torch_geometric missing"):
                importlib.import_module('glycowork.ml.models')
            with pytest.raises(ImportError, match="torch missing;"):
                importlib.import_module('glycowork.ml.inference')
            with pytest.raises(ImportError, match="torch missing;"):
                importlib.import_module('glycowork.ml.model_training')
        with patch.dict('sys.modules', {'glyles': None, 'rdkit': None}):
            processing = importlib.import_module('glycowork.ml.processing')
            data = processing.iupac2mol("Gal(b1-4)Glc")  # neither is needed any more
            assert data.smiles and len(data["tree"].nodes) == 2
    finally:
        # Restore original states
        if original_processing is not None:
            sys.modules['glycowork.ml.processing'] = original_processing
        elif 'glycowork.ml.processing' in sys.modules:
            del sys.modules['glycowork.ml.processing']
        if original_models is not None:
            sys.modules['glycowork.ml.models'] = original_models
        elif 'glycowork.ml.models' in sys.modules:
            del sys.modules['glycowork.ml.models']
        if original_inference is not None:
            sys.modules['glycowork.ml.inference'] = original_inference
        elif 'glycowork.ml.inference' in sys.modules:
            del sys.modules['glycowork.ml.inference']
        if original_model_training is not None:
            sys.modules['glycowork.ml.model_training'] = original_model_training
        elif 'glycowork.ml.model_training' in sys.modules:
            del sys.modules['glycowork.ml.model_training']


@pytest.mark.parametrize("glycan", GLYCAN_TEST_CASES)
def test_graph_to_string_int(glycan: str):
    """This test assumes that the function gylcan_to_graph_int is correct."""
    label = glycan_to_nxGraph(glycan)
    target = glycan_to_nxGraph(graph_to_string(label))
    assert nx.is_isomorphic(label, target, node_match=iso.categorical_node_match("string_labels", ""))


def test_get_mono():
    try:
        get_mono("wrong_wrong")
        return False
    except:
        pass


def test_module_imports():
    from glycowork.motif import graph, annotate, draw, analysis
    import glycowork
    from importlib.metadata import PackageNotFoundError
    with patch('importlib.metadata.version', side_effect = PackageNotFoundError('glycowork')):  # a source checkout on sys.path has no installed metadata
        assert importlib.reload(glycowork).__version__ == 'unknown'
    assert importlib.reload(glycowork).__version__ != 'unknown'
    assert glycowork.GlycoDraw is draw.GlycoDraw and glycowork.motif.draw is draw
    # Each module loads only what it uses: importing glycowork loads nothing, parsing, canonicalizing, weighing, and writing SMILES load neither numpy nor pandas nor the drawing code, and building a network loads no scipy
    code = ("import sys, glycowork; from glycowork.motif.processing import canonicalize_iupac, IUPAC_to_SMILES; from glycowork.motif.tokenization import glycan_to_mass; "
            "canonicalize_iupac(['Neu5Aca2-3Galb1-4GlcNAc']); IUPAC_to_SMILES('Neu5Ac(a2-3)Gal(b1-4)GlcNAc'); glycan_to_mass('Neu5Ac(a2-3)Gal(b1-4)GlcNAc'); "
            "print(sorted({'numpy', 'pandas', 'networkx', 'scipy', 'glycowork.motif.draw'} & set(sys.modules)))")
    assert subprocess.run([sys.executable, '-c', code], capture_output = True, text = True, stdin = subprocess.DEVNULL).stdout.strip() == '[]'
    code = ("import sys; from glycowork.network.biosynthesis import construct_network; "
            "construct_network(['Gal(b1-4)GlcNAc(b1-2)Man(a1-3)[Man(a1-6)]Man(b1-4)GlcNAc(b1-4)GlcNAc', 'GlcNAc(b1-2)Man(a1-3)[Man(a1-6)]Man(b1-4)GlcNAc(b1-4)GlcNAc']); print('scipy.special' in sys.modules)")
    assert subprocess.run([sys.executable, '-c', code], capture_output = True, text = True, stdin = subprocess.DEVNULL).stdout.strip() == 'False'


def test_graph_to_string():
    assert graph_to_string("Gal(b1-3)GlcNAc") == "Gal(b1-3)GlcNAc"
    # Complex cases
    assert graph_to_string(glycan_to_nxGraph("Gal(a1-3)[Fuc(a1-2)]Gal(b1-4)GlcNAc(b1-6)[Gal(a1-3)[Fuc(a1-2)]Gal(b1-4)GlcNAc(b1-3)]GalNAc")) == "Fuc(a1-2)[Gal(a1-3)]Gal(b1-4)GlcNAc(b1-3)[Fuc(a1-2)[Gal(a1-3)]Gal(b1-4)GlcNAc(b1-6)]GalNAc"
    result = graph_to_string(glycan_to_nxGraph("Gal(a1-3)[Fuc(a1-2)Gal(b1-4)[Fuc(a1-3)]GlcNAc(b1-6)]Gal(b1-4)GlcNAc(b1-6)[Gal(a1-3)[Fuc(a1-2)]Gal(b1-4)GlcNAc(b1-3)]GalNAc"))
    assert result == "Fuc(a1-2)Gal(b1-4)[Fuc(a1-3)]GlcNAc(b1-6)[Gal(a1-3)]Gal(b1-4)GlcNAc(b1-6)[Fuc(a1-2)[Gal(a1-3)]Gal(b1-4)GlcNAc(b1-3)]GalNAc"
    assert graph_to_string(glycan_to_nxGraph("Xyl(b1-2)[Man(a1-3)][Man(a1-6)][GlcNAc(b1-4)]Man(b1-4)GlcNAc(b1-4)GlcNAc")) == "Xyl(b1-2)[Man(a1-3)][GlcNAc(b1-4)][Man(a1-6)]Man(b1-4)GlcNAc(b1-4)GlcNAc"
    assert graph_to_string(glycan_to_nxGraph('Man(a1-3)[Xyl(b1-2)][Man(a1-6)]Man(b1-4)GlcNAc(b1-4)[Fuc(a1-3)][Fuc(a1-6)]GlcNAc')) == "Xyl(b1-2)[Man(a1-3)][Man(a1-6)]Man(b1-4)GlcNAc(b1-4)[Fuc(a1-3)][Fuc(a1-6)]GlcNAc"
    # Mode for GlycoDraw
    result = graph_to_string(glycan_to_nxGraph("Neu5Ac(a2-3)Gal(b1-4)[Fuc(a1-3)]GlcNAc(b1-2)[Neu5Ac(a2-3)Gal(b1-4)GlcNAc(b1-4)]Man(a1-3)[Neu5Ac(a2-3)Gal(b1-4)[Fuc(a1-3)]GlcNAc(b1-2)[Neu5Ac(a2-3)Gal(b1-4)GlcNAc(b1-6)]Man(a1-6)][GlcNAc(b1-4)]Man(b1-4)GlcNAc(b1-4)[Fuc(a1-6)]GlcNAc"), order_by="linkage")
    assert result == "Neu5Ac(a2-3)Gal(b1-4)[Fuc(a1-3)]GlcNAc(b1-2)[Neu5Ac(a2-3)Gal(b1-4)GlcNAc(b1-4)]Man(a1-3)[Neu5Ac(a2-3)Gal(b1-4)[Fuc(a1-3)]GlcNAc(b1-2)[Neu5Ac(a2-3)Gal(b1-4)GlcNAc(b1-6)]Man(a1-6)][GlcNAc(b1-4)]Man(b1-4)GlcNAc(b1-4)[Fuc(a1-6)]GlcNAc"
    result = graph_to_string(glycan_to_nxGraph("Neu5Ac(a2-3)Gal(b1-4)[Fuc(a1-3)]GlcNAc(b1-2)Man(a1-3)[Neu5Gc(a2-6)Gal(b1-4)GlcNAc(b1-2)Man(a1-6)][GlcNAc(b1-4)]Man(b1-4)GlcNAc(b1-4)[Fuc(a1-6)]GlcNAc"), order_by="linkage")
    assert result == "Neu5Ac(a2-3)Gal(b1-4)[Fuc(a1-3)]GlcNAc(b1-2)Man(a1-3)[Neu5Gc(a2-6)Gal(b1-4)GlcNAc(b1-2)Man(a1-6)][GlcNAc(b1-4)]Man(b1-4)GlcNAc(b1-4)[Fuc(a1-6)]GlcNAc"
    result = graph_to_string(glycan_to_nxGraph("Gal(b1-4)[Fuc(a1-3)]GlcNAc(b1-2)[GlcNAc(b1-4)]Man(a1-3)[Gal(b1-4)GlcNAc(b1-2)[Fuc(a1-3)[Gal(b1-4)]GlcNAc(b1-6)]Man(a1-6)][GlcNAc(b1-4)]Man(b1-4)GlcNAc(b1-4)[Fuc(a1-6)]GlcNAc"), order_by="linkage")
    assert result == "Fuc(a1-3)[Gal(b1-4)]GlcNAc(b1-2)[GlcNAc(b1-4)]Man(a1-3)[Gal(b1-4)GlcNAc(b1-2)[Fuc(a1-3)[Gal(b1-4)]GlcNAc(b1-6)]Man(a1-6)][GlcNAc(b1-4)]Man(b1-4)GlcNAc(b1-4)[Fuc(a1-6)]GlcNAc"
    assert graph_to_string(glycan_to_nxGraph("Neu5Ac(a2-3)Gal(b1-4)GlcNAc(b1-6)[Gal(b1-3)]GalNAc"), order_by="linkage") == "Gal(b1-3)[Neu5Ac(a2-3)Gal(b1-4)GlcNAc(b1-6)]GalNAc"
    assert graph_to_string(glycan_to_nxGraph("Neu5Ac(a2-3)Gal(b1-4)GlcNAc(b1-2)Man(a1-6)[Man(a1-3)]Man(b1-4)GlcNAc(b1-4)[Fuc(a1-6)]GlcNAc"), order_by="linkage") == "Man(a1-3)[Neu5Ac(a2-3)Gal(b1-4)GlcNAc(b1-2)Man(a1-6)]Man(b1-4)GlcNAc(b1-4)[Fuc(a1-6)]GlcNAc"
    assert graph_to_string(glycan_to_nxGraph("Neu5Ac(a2-?)Gal(b1-4)GlcNAc(b1-2)Man(a1-3)[Fuc(a1-2)Gal(b1-4)[Fuc(a1-3)]GlcNAc(b1-2)Man(a1-6)][GlcNAc(b1-4)]Man(b1-4)GlcNAc(b1-4)[Fuc(a1-6)]GlcNAc"), order_by="linkage") == "Neu5Ac(a2-?)Gal(b1-4)GlcNAc(b1-2)Man(a1-3)[Fuc(a1-2)Gal(b1-4)[Fuc(a1-3)]GlcNAc(b1-2)Man(a1-6)][GlcNAc(b1-4)]Man(b1-4)GlcNAc(b1-4)[Fuc(a1-6)]GlcNAc"
    assert graph_to_string(glycan_to_nxGraph("Neu5Ac(a2-3)Gal(b1-4)GlcNAc(b1-2)[Gal(b1-4)GlcNAc(b1-4)]Man(a1-3)[Gal(b1-4)GlcNAc(b1-2)Man(a1-6)]Man(b1-4)GlcNAc(b1-4)[Fuc(a1-6)]GlcNAc"),
                      order_by = "linkage") == "Neu5Ac(a2-3)Gal(b1-4)GlcNAc(b1-2)[Gal(b1-4)GlcNAc(b1-4)]Man(a1-3)[Gal(b1-4)GlcNAc(b1-2)Man(a1-6)]Man(b1-4)GlcNAc(b1-4)[Fuc(a1-6)]GlcNAc"
    assert graph_to_string(glycan_to_nxGraph("Fuc(a1-?)[Gal(b1-?)]GlcNAc(b1-2)Man(a1-6)[Man(a1-2)Man(a1-3)]Man(b1-4)GlcNAc(b1-4)[Fuc(a1-6)]GlcNAc"),
                      order_by = "linkage") == "Man(a1-2)Man(a1-3)[Fuc(a1-?)[Gal(b1-?)]GlcNAc(b1-2)Man(a1-6)]Man(b1-4)GlcNAc(b1-4)[Fuc(a1-6)]GlcNAc"
    assert graph_to_string(glycan_to_nxGraph("Gal(b1-4)GlcNAc(b1-6)[GlcNAc(b1-3)]Gal(b1-4)Glc"),
                           order_by = "linkage") == "GlcNAc(b1-3)[Gal(b1-4)GlcNAc(b1-6)]Gal(b1-4)Glc"
    # An anchored floating bit must survive the round trip instead of collapsing into the merged linkage
    anchored = "{Gal(b1-4)[Fuc^(a1-3)]GlcNAc|GlcNAc(b1-4)[Fuc^(a1-6)]GlcNAc}Gal(b1-4)GlcNAc(b1-2)Man(a1-3)[Man(a1-6)]Man(b1-4)GlcNAc(b1-4)GlcNAc"
    assert canonicalize_iupac(graph_to_string(glycan_to_nxGraph(anchored))) == canonicalize_iupac(anchored)
    assert graph_to_string(glycan_to_nxGraph("{Fuc(a1-3/6)}Gal(b1-4)GlcNAc")) == "{Fuc(a1-3/6)}Gal(b1-4)GlcNAc"


def test_canonicalize_iupac():
    assert canonicalize_iupac("1,5-Anhydro-Hex") == "1,5-Anhydro-Hex"  # a lone anhydro residue outside lib keeps its prefix whole
    assert canonicalize_iupac("WURCS=2.0/1,1,0/[a21122h-1b_1-5_6-7]/1/") == "6,7-Anhydro-DDGalHep"  # G94602SX: the anomer letter of a lone residue is no linker
    with pytest.raises(ValueError, match = 'unknown ring and carbonyl'):
        wurcs_to_iupac("WURCS=2.0/1,1,0/[uU122h]/1/")
    # Test basic cleanup
    assert canonicalize_iupac("Galb4GlcNAc") == "Gal(b1-4)GlcNAc"
    assert canonicalize_iupac("{Gal(?1-3/4/)}Gal(b1-4)GlcNAc(b1-2)Man(a1-3)[Man(a1-6)]Man(b1-4)GlcNAc(b1-4)GlcNAc") == "{Gal(?1-3/4)}Gal(b1-4)GlcNAc(b1-2)Man(a1-3)[Man(a1-6)]Man(b1-4)GlcNAc(b1-4)GlcNAc"  # a stray slash ending a linkage, not a residue 'Gal?1-3/4/'
    assert canonicalize_iupac("Gal(b1-/3/4)GlcNAc") == "Gal(b1-3/4)GlcNAc"
    assert canonicalize_iupac("'Galb4GlcNAc'") == "Gal(b1-4)GlcNAc"
    assert canonicalize_iupac("Neu5Ac(α2‐3)Gal(β1‐4)[Fuc(α1‐3)]GlcNAc") == "Neu5Ac(a2-3)Gal(b1-4)[Fuc(a1-3)]GlcNAc"  # U+2010 hyphen from PDF copy-paste
    assert canonicalize_iupac("Galβ1‑4GlcNAcβ1−3Galβ1—4Glc") == "Gal(b1-4)GlcNAc(b1-3)Gal(b1-4)Glc"  # non-breaking hyphen, minus sign, em dash
    assert canonicalize_iupac("{Gal(b1-4)}{Neu5Ac(a2-3)}Gal(b1-4)GlcNAc") == "{Neu5Ac(a2-3)}{Gal(b1-4)}Gal(b1-4)GlcNAc"
    assert canonicalize_iupac("{Gal(b1-4)}{Neu5Ac(a2-3)}Gal(b1-4)[Fuc(a1-3)]GlcNAc") == "{Neu5Ac(a2-3)}{Gal(b1-4)}Fuc(a1-3)[Gal(b1-4)]GlcNAc"
    assert canonicalize_iupac("Fucα2Galβ1-4GlcNAcβ1-3(NeuAcα2-3Galβ1-4GlcNAcβ1-6)Galβ1-4GlcNAcol") == "Fuc(a1-2)Gal(b1-4)GlcNAc(b1-3)[Neu5Ac(a2-3)Gal(b1-4)GlcNAc(b1-6)]Gal(b1-4)GlcNAc"
    assert canonicalize_iupac("Fucα1-2Galβ1-4GlcNAcβ1-3(Fucα1-2Galβ1-4GlcNAcβ1-6)Galβ1-4GlcNAcβ1-3Galβ1-4Glcβ-") == "Fuc(a1-2)Gal(b1-4)GlcNAc(b1-3)[Fuc(a1-2)Gal(b1-4)GlcNAc(b1-6)]Gal(b1-4)GlcNAc(b1-3)Gal(b1-4)Glc"
    assert canonicalize_iupac("Gal(z1-z)Gal(b1-3)GalNAc") == "Gal(?1-?)Gal(b1-3)GalNAc"
    assert canonicalize_iupac("Neu9,5Ac(a2-3)Gal(b1-3)GalNAc") == "Neu5Ac9Ac(a2-3)Gal(b1-3)GalNAc"
    # a position list of methyl groups, also after a residue whose name ends in an anomer's letter, and a linkage written with a comma beside it
    assert canonicalize_iupac('Rha2,3,4Me3(a1-3)Man') == 'Rha2Me3Me4Me(a1-3)Man' and canonicalize_iupac('Man2Me,3Me(a1-3)Man') == canonicalize_iupac('Man2,3Me2(a1-3)Man') == 'Man2Me3Me(a1-3)Man'
    assert canonicalize_iupac('Ara2,3S2(a1-3)Gal') == 'Ara2S3S(a1-3)Gal' and canonicalize_iupac('Rhaa1,3Man') == 'Rha(a1-3)Man' and canonicalize_iupac('Neu5Aca2,3Galb1,4Glc') == 'Neu5Ac(a2-3)Gal(b1-4)Glc'
    assert canonicalize_iupac("Neu9Ac,5Ac(a2-3)Gal(b1-3)GalNAc") == "Neu5Ac9Ac(a2-3)Gal(b1-3)GalNAc"
    assert canonicalize_iupac("-3)[aDGalf(1-2)aLRhap(1-4)]bDGalp(1-4)aDGlcp(1-4)bDGlcpA(1-3)Ac(1-2)bDGalpN(1-") == "[Galf(a1-2)Rha(a1-4)]Gal(b1-4)Glc(a1-4)GlcA(b1-3)GalNAc(b1-3)Gal"
    assert canonicalize_iupac("Neu5Ac(a2-z)Gal(b1-3)GalNAc") == "Neu5Ac(a2-3/6)Gal(b1-3)GalNAc"
    assert canonicalize_iupac("Neu5Aca2-3Galb1-3{Neu5Aca2-6}GalNAc") == "Neu5Ac(a2-3)Gal(b1-3)[Neu5Ac(a2-6)]GalNAc"
    assert canonicalize_iupac("Gal(a1-2)[Man(a1-3)D-Rha(a1-3)][Rha2Me3Me(a1-2)D-Ara(b1-3)Rha(b1-4)Xyl(b1-4)]Fuc(a1-3)[Xyl(b1-4)]Glc") == "Rha2Me3Me(a1-2)D-Ara(b1-3)Rha(b1-4)Xyl(b1-4)[Man(a1-3)D-Rha(a1-3)][Gal(a1-2)]Fuc(a1-3)[Xyl(b1-4)]Glc"
    assert canonicalize_iupac("Fuca2Galb3GalNAc") == "Fuc(a1-2)Gal(b1-3)GalNAc"
    assert canonicalize_iupac("bGal14GlcNAc") == "Gal(b1-4)GlcNAc"
    assert canonicalize_iupac("aMan13(aMan16)Man") == "Man(a1-3)[Man(a1-6)]Man"
    assert canonicalize_iupac("bGal13bGalNAc14(aNeuAc23)bGal14Glc") == "Gal(b1-3)GalNAc(b1-4)[Neu5Ac(a2-3)]Gal(b1-4)Glc"
    assert canonicalize_iupac("Mana12Man") == "Man(a1-2)Man"
    assert canonicalize_iupac("Rib5P-ol(5-4)Glc6PEtN(b1-3)Gal(b1-3)GalNAc(b1-4)Rib5P-ol") == "Rib5P-ol(5-4)Glc6PEtN(b1-3)Gal(b1-3)GalNAc(b1-4)Rib5P-ol"
    assert canonicalize_iupac("Neu5Ac-α-2,6-Gal-β-1,3-GlcNAc-β-Sp") == "Neu5Ac(a2-6)Gal(b1-3)GlcNAc"
    assert canonicalize_iupac("GlcNAc-α-1,3-(Glc-α-1,2-Glc-α-1,2)-Gal-α-1,3-Glc-α-Sp") == "Glc(a1-2)Glc(a1-2)[GlcNAc(a1-3)]Gal(a1-3)Glc"
    assert canonicalize_iupac('GlcNAcβ(1-2)Manα(1-3)[Neu5Acα(2-6)Galβ(1-4)GlcNAcβ(1-2)Manα(1-6)]Manβ(1-4)GlcNAcβ(1-4)[Fucα(1-6)]GlcNAc' ) ==  'Neu5Ac(a2-6)Gal(b1-4)GlcNAc(b1-2)Man(a1-6)[GlcNAc(b1-2)Man(a1-3)]Man(b1-4)GlcNAc(b1-4)[Fuc(a1-6)]GlcNAc'
    assert canonicalize_iupac("Sorf(a2-1b)[L-Glc(b1-6)]L-Tal") == "Sorf(a2-1)[L-Glc(b1-6)]L-Tal"
    assert canonicalize_iupac("Psif(a2-1b)Glc") == "Psif(a2-1)Glc"
    assert canonicalize_iupac("Glc(a1-4)2,3-Anhydro-Man(a1-4)Glc(a1-4)Glc") == "Glc(a1-4)2,3-Anhydro-Man(a1-4)Glc(a1-4)Glc"
    assert canonicalize_iupac("NeuAcalpha2-3Galbeta1-3GalNAcbeta1-4(NeuAcalpha2-8NeuGcalpha2-3)Galbeta1-4Glcbeta-Cer") == "Neu5Ac(a2-3)Gal(b1-3)GalNAc(b1-4)[Neu5Ac(a2-8)Neu5Gc(a2-3)]Gal(b1-4)Glc1Cer"
    assert canonicalize_iupac("Galβ1-3(6SGlcNAcβ1-6)GalNAcol") == "Gal(b1-3)[GlcNAc6S(b1-6)]GalNAc"
    assert canonicalize_iupac("GlcNAc/GalNAc(?1-3/4)Gal(b1-3)GalNAc") == "GalNAc/GlcNAc(?1-3/4)Gal(b1-3)GalNAc"
    assert canonicalize_iupac("GlcNAcβ1-3Galβ1-4GlcNAcββ1-6Galβ1-4Glcol") == "GlcNAc(b1-3)Gal(b1-4)GlcNAc(b1-6)Gal(b1-4)Glc-ol"
    assert canonicalize_iupac("Neuac + Gal(b1-3)[Gal-GlcNAc(b1-6)]GalNAc") == "{Neu5Ac(a2-3/6)}Gal(?1-?)GlcNAc(b1-6)[Gal(b1-3)]GalNAc"
    assert canonicalize_iupac("Gal3S-[NeuAca2-6]GlcNAc-Gal(b1-3)GalNAc") == "Neu5Ac(a2-6)[Gal3S(?1-?)]GlcNAc(?1-?)Gal(b1-3)GalNAc"
    assert canonicalize_iupac("Manα-Manβ-Glc") == "Man(a1-?)Man(b1-?)Glc"
    assert canonicalize_iupac("Gal((b1-4))Glc") == "Gal(b1-4)Glc"
    assert canonicalize_iupac("Galb1-Glcb1-4Man") == "Gal(b1-?)Glc(b1-4)Man"
    assert canonicalize_iupac('Rha(a1-2)Quia') == "Rha(a1-2)Qui"
    # Test linkage uncertainty
    assert canonicalize_iupac("Gal-GlcNAc") == "Gal(?1-?)GlcNAc"
    assert canonicalize_iupac("Gal(b1-3/4)Gal(b1-4)GlcNAc") == "Gal(b1-3/4)Gal(b1-4)GlcNAc"
    assert canonicalize_iupac("Gal+Gal(b1-4)GlcNAc") == "{Gal(?1-?)}Gal(b1-4)GlcNAc"
    assert canonicalize_iupac("NeuAcα2-6Galβ1-4(6S)GlcNAcβ1-2Manα1-3(Manα-Manα1-6)Manβ1-4GlcNAcβ1-4(Fucα1-6)GlcNAcol") == "Neu5Ac(a2-6)Gal(b1-4)GlcNAc6S(b1-2)Man(a1-3)[Man(a1-?)Man(a1-6)]Man(b1-4)GlcNAc(b1-4)[Fuc(a1-6)]GlcNAc"
    assert canonicalize_iupac("Neu5Ac{Galb1-3(Neu5Aca2-6)GalNAc") == "{Neu5Ac(a2-3/6)}Gal(b1-3)[Neu5Ac(a2-6)]GalNAc"
    # Test modification handling
    assert canonicalize_iupac("Neu5,9Ac2a2-6Galb1-4GlcNAcb-Sp8") == "Neu5Ac9Ac(a2-6)Gal(b1-4)GlcNAc"
    assert canonicalize_iupac("Neu4,5Ac2a2-6Galb1-4GlcNAcb-Sp8") == "Neu4Ac5Ac(a2-6)Gal(b1-4)GlcNAc"
    assert canonicalize_iupac("Rhaa1-3Rhab1-4Glcb-Sp8") == "Rha(a1-3)Rha(b1-4)Glc"
    assert canonicalize_iupac("Ribb1-4Glc") == "Rib(b1-4)Glc"
    assert canonicalize_iupac("Rha?1-?Rha?1-?Gal") == "Rha(?1-?)Rha(?1-?)Gal"
    assert canonicalize_iupac(
        "Rhaaa1-3Galaa1-3GlcNAcbb1-4GlcNAc") == "Rha(a1-3)Gal(a1-3)GlcNAc(b1-4)GlcNAc"  # doubled anomers still collapse, also after a residue ending in its anomer letter
    assert canonicalize_iupac("Neu5Acα2-3/6Galβ1-4GlcNAcβ-Sp8") == "Neu5Ac(a2-3/6)Gal(b1-4)GlcNAc"
    assert canonicalize_iupac("Neu5Aca2-3/6Gal(b1-4)Glc") == "Neu5Ac(a2-3/6)Gal(b1-4)Glc"
    assert canonicalize_iupac("GlcAb1,3GalNAcb1,4GlcAb1,3GalNAc") == "GlcA(b1-3)GalNAc(b1-4)GlcA(b1-3)GalNAc"
    assert canonicalize_iupac("IdoAa1,4GlcNS") == "IdoA(a1-4)GlcNS"
    assert canonicalize_iupac("Kdnα2,?Kdn") == "Kdn(a2-?)Kdn"
    assert canonicalize_iupac("Gala1-2[Cola1-3]Manb-Sp8") == "Gal(a1-2)[Col(a1-3)]Man"
    assert canonicalize_iupac("Bac2Ac(a1-4)ManA2NAc3NAc(b1-4)Glc2NAc3NAc-aric") == "Bac2Ac(a1-4)ManA2NAc3NAc(b1-4)Glc2NAc3NAc-aric"
    assert canonicalize_iupac("Neu5Acα2-3Galβ1-3GalNAcα1-O-Ser/Thr") == "Neu5Ac(a2-3)Gal(b1-3)GalNAc"
    assert canonicalize_iupac("Galβ1-4Glcβ1-1'Cer") == "Gal(b1-4)Glc1Cer"
    assert canonicalize_iupac("Galβ1-4GlcβCer") == "Gal(b1-4)Glc1Cer"
    assert canonicalize_iupac("GlcNAcβ1-7LDManHepα1-6Glc") == "GlcNAc(b1-7)LDManHep(a1-6)Glc"
    assert canonicalize_iupac("GlcNAc(b1-6)Man6P(a1-2)Man") == "GlcNAc(b1-6)Man6P(a1-2)Man"
    assert canonicalize_iupac("[Glc(b1-2)]Rib5P-ol(1-5)Rib5P-ol") == "[Glc(b1-2)]Rib5P-ol(1-5)Rib5P-ol"
    assert canonicalize_iupac("Rib1N5PP-ol(5-5)Ribf1N") == "Rib1N5PP-ol(5-5)Ribf1N"  # the b of Rib and the a of Ala are no anomers
    assert canonicalize_iupac("Gal(b1-4)GlcNAcA3NFoAla6N") == "Gal(b1-4)GlcNAcA3NFoAla6N"
    assert canonicalize_iupac("QuiNAc(a1-8)DL-3,9dGalNon5NAc7NAc-ulosonic(b2-3)FucNAm1Me") == "QuiNAc(a1-8)DL-3,9dGalNon5NAc7NAc-ulosonic(b2-3)FucNAm1Me"  # 3,9-dideoxy, not a 3-9 linkage
    assert canonicalize_iupac("GalNAc(a1-3)Bac1N2Ac4Ac") == "GalNAc(a1-3)Bac1N2Ac4Ac"  # only a 2-amino N2Ac is an NAc
    assert canonicalize_iupac("Fuc(a1-3)GlcNAc(b1-3)Glc1EtN2Ac") == "Fuc(a1-3)GlcNAc(b1-3)Glc1EtN2Ac"
    assert canonicalize_iupac("Gal(b1-3/4)GlcNAc(b1-6)[Neu5Ac(a2-6)]GalNAc") == "Gal(b1-3/4)GlcNAc(b1-?)[Neu5Ac(a2-3/6)]GalNAc"  # a sialic acid made uncertain by a position clash gets its default in the first pass, not the second
    assert canonicalize_iupac("Araf2Ac3Ac5Ac(a1-6)Glc") == "Araf2Ac3Ac5Ac(a1-6)Glc"
    assert canonicalize_iupac("Glc(b1-5)[L-6dGalHep(a1-2)L-6dGalHep(a1-2)]L-6dGalHepOP(a1-4)Glc") == "L-6dGalHep(a1-2)L-6dGalHep(a1-2)[Glc(b1-5)]L-6dGalHepOP(a1-4)Glc"
    assert canonicalize_iupac(canonicalize_iupac("Neu5Ac(a2-8)Neu5Ac(a2-3)Gal(b1-4)[Neu5Ac(a2-3)[Gal(b1-3)]GalNAc(b1-4)]Glc1Cer")) == canonicalize_iupac("Neu5Ac(a2-8)Neu5Ac(a2-3)Gal(b1-4)[Neu5Ac(a2-3)[Gal(b1-3)]GalNAc(b1-4)]Glc1Cer")
    assert canonicalize_iupac("Galβ1-3GalNAcα1-O-Ser") == canonicalize_iupac("Gal(b1-3)GalNAc(a1-O)Ser") == "Gal(b1-3)GalNAc1Ser"  # glycosidic atom notation
    assert canonicalize_iupac("Neu5Ac(α2→3)Gal(β1→3)GalNAcα1-O-Thr") == "Neu5Ac(a2-3)Gal(b1-3)GalNAc1Thr"
    assert canonicalize_iupac("Man(a1-3)[Man(a1-6)]Man(b1-4)GlcNAc(b1-4)GlcNAc(b1-N)Asn") == "Man(a1-3)[Man(a1-6)]Man(b1-4)GlcNAc(b1-4)GlcNAc1Asn"
    assert canonicalize_iupac("Galβ1-3GalNAcα1-Ser/Thr") == "Gal(b1-3)GalNAc"
    assert canonicalize_iupac("Neu5Acα2-3Galβ1-4Glcβ1-1'Cer") == canonicalize_iupac("Neu5Ac(a2-3)Gal(b1-4)Glc(b1-1')Cer") == "Neu5Ac(a2-3)Gal(b1-4)Glc1Cer"
    assert canonicalize_iupac("Neu5Ac-α2,6-Gal-β1,4-GlcNAc") == "Neu5Ac(a2-6)Gal(b1-4)GlcNAc"
    assert canonicalize_iupac("Gal(b1-4)[Fuc(a1-3)]GlcNAc-OH") == "Fuc(a1-3)[Gal(b1-4)]GlcNAc"  # not GLYCAM, and GlcNAc keeps its Ac
    assert canonicalize_iupac("Galb1-4GlcNAc-OH") == "Gal(b1-4)GlcNAc"
    assert canonicalize_iupac("Neu5Acα2-3Galβ1-4GlcNAcβ1-") == "Neu5Ac(a2-3)Gal(b1-4)GlcNAc(b1-?)"  # crashed with IndexError
    assert canonicalize_iupac("3-O-Sulfo-Galβ1-4GlcNAc") == canonicalize_iupac("3-O-SO3-Galβ1-4GlcNAc") == "Gal3S(b1-4)GlcNAc"
    assert canonicalize_iupac("Neu5Acα2-3Galβ1-4(Fucα1-3)(6-sulfo)GlcNAc") == "Neu5Ac(a2-3)Gal(b1-4)[Fuc(a1-3)]GlcNAc6S"
    assert canonicalize_iupac("6-phospho-Manα1-2Man") == "Man6P(a1-2)Man"
    assert canonicalize_iupac("6-H2PO3Mana-Sp6") == "Man6P"  # CFG array names
    assert canonicalize_iupac("Neu5Aca2-3(6-O-Su)Galb1-4GlcNAcb-Sp8") == "Neu5Ac(a2-3)Gal6S(b1-4)GlcNAc"
    assert canonicalize_iupac("[][b-D-GlcpNAc]{[(4+1)][b-D-GlcpNAc]{[(4+1)][b-D-Manp]{[(3+1)][a-D-Manp]{[(2+1)][b-D-GlcpNAc]{[(4+1)][b-D-Galp]{[(6+2)][a-D-Neup5Ac]{}}}}[(6+1)][a-D-Manp]{[(2+1)][b-D-GlcpNAc]{[(4+1)][b-D-Galp]{}}}}}[(6+1)][a-L-Fucp]{}}") == "Neu5Ac(a2-6)Gal(b1-4)GlcNAc(b1-2)Man(a1-3)[Gal(b1-4)GlcNAc(b1-2)Man(a1-6)]Man(b1-4)GlcNAc(b1-4)[Fuc(a1-6)]GlcNAc"  # LINUCS
    assert canonicalize_iupac("[][a-D-Glcp]{[(1+1)][a-D-Glcp]{}}") == "Glc(a1-1)Glc"
    assert canonicalize_iupac("[][b-D-GlcpNAc]{[(-1+1)][b-D-Galp]{}}") == "Gal(b1-?)GlcNAc"
    with pytest.raises(ValueError, match = "LINUCS"):
        canonicalize_iupac("[][b-D-GlcpNAc]{[(4+1)][b-D-GlcpNAc]{")
    assert canonicalize_iupac("6SGal(b1-4)GlcNAc") == "Gal6S(b1-4)GlcNAc"
    assert canonicalize_iupac("(6S)Galb1-4GlcNAcb-Sp0") == "Gal6S(b1-4)GlcNAc"
    assert canonicalize_iupac("(6S)(4S)Galb1-4GlcNAcb-Sp0") == "Gal4S6S(b1-4)GlcNAc"
    assert canonicalize_iupac("S+NeuAcα2-6(Galβ1-3)GlcNAcβ1-3Galβ1-4Glcol") == "{OS}Gal(b1-3)[Neu5Ac(a2-6)]GlcNAc(b1-3)Gal(b1-4)Glc-ol"
    assert canonicalize_iupac("Gal(b1-4)Glc-olS") == "Gal(b1-4)GlcOS-ol"
    assert canonicalize_iupac("SGalNAc(b1-4)GlcNAc") == "GalNAcOS(b1-4)GlcNAc"
    assert canonicalize_iupac("S-Gal(b1-4)Glc-ol") == "GalOS(b1-4)Glc-ol"
    assert canonicalize_iupac("SGaNAcb1-4SGlcNac") == "GalNAcOS(b1-4)GlcNAcOS"
    assert canonicalize_iupac("Rha(a1-2)Ara4S") == "Rha(a1-2)Ara4S"
    assert canonicalize_iupac("GalNAc(a1-3)GalNAc(b1-3)[D-Fuc3NAc(a1-4)]Gal(a1-4)Glc") == "GalNAc(a1-3)GalNAc(b1-3)[D-Fuc3NAc(a1-4)]Gal(a1-4)Glc"
    assert canonicalize_iupac("Gal4,6Pyr") == "Gal4Pyr6Pyr"
    assert canonicalize_iupac("Rha(a1-P-4)Man(b1-4)GlcNAc") == "Rha1P(a1-4)Man(b1-4)GlcNAc"  # linkage-phosphate outside a repeat unit
    # an alditol donor too, and never as an ether: the SMILES writer read a1-P-6 as a1-6, so Rib-ol(1-P-5)Rib-ol weighed 80 Da light
    assert canonicalize_iupac("Rib-ol(1-P-5)Rib-ol") == "Rib1P-ol(1-5)Rib-ol" and glycan_to_mass("Rib-ol(1-P-5)Rib-ol") == glycan_to_mass("Rib5P-ol(1-3)Rib-ol")
    with pytest.raises(GlycanSMILESError, match = "runs through a phosphate"):
        glycan_to_smiles("Glc(a1-P-6)Glc")
    assert canonicalize_iupac("Neu5Acα2-3(6-O-sulfo)Galβ1-4Glc") == "Neu5Ac(a2-3)Gal6S(b1-4)Glc"
    assert canonicalize_iupac("D-Fuc(a1-2)[S-6]Glc(b1-4)GlcNAc(b1-4)Glc(b1-2)Glc") == "D-Fuc(a1-2)Glc6S(b1-4)GlcNAc(b1-4)Glc(b1-2)Glc"
    assert canonicalize_iupac("Fuc(a1-3)[Gal3/6S(b1-4)]GlcNAc(b1-2)Man") == "Fuc(a1-3)[Gal3/6S(b1-4)]GlcNAc(b1-2)Man"
    # Test sanitization
    assert canonicalize_iupac("GlcNAc(b1-2)[GlcNAc(b1-2)]Man") == "GlcNAc(b1-?)[GlcNAc(b1-?)]Man"
    assert canonicalize_iupac("Gal(b1-4)GlcNAc(b1-2)[Gal(b1-4)GlcNAc(b1-2)]Man") == "Gal(b1-4)GlcNAc(b1-?)[Gal(b1-4)GlcNAc(b1-?)]Man"
    assert canonicalize_iupac("Gal(b1-2)GlcNAc") == "Gal(b1-?)GlcNAc"
    assert canonicalize_iupac("GlcNAc(b1-3)Gal3S") == "GlcNAc(b1-?)Gal3S"
    # Test lookup
    assert canonicalize_iupac("LacNAc") == "Gal(b1-4)GlcNAc"
    assert canonicalize_iupac("LEWISX") == "Fuc(a1-3)[Gal(b1-4)]GlcNAc"
    assert canonicalize_iupac("3'-FL") == "Fuc(a1-3)[Gal(b1-4)]Glc-ol"
    assert canonicalize_iupac("LNFP VI") == canonicalize_iupac("lnfp-vi") == "Gal(b1-4)GlcNAc(b1-3)Gal(b1-4)[Fuc(a1-3)]Glc-ol"  # separators do not matter
    assert canonicalize_iupac("sialyl Lewis A") == "Neu5Ac(a2-3)Gal(b1-3)[Fuc(a1-4)]GlcNAc"
    assert canonicalize_iupac("HNK-1") == "GlcA3S(b1-3)Gal(b1-4)GlcNAc"
    assert canonicalize_iupac("Globo H") == "Fuc(a1-2)Gal(b1-3)GalNAc(b1-3)Gal(a1-4)Gal(b1-4)Glc1Cer"
    assert canonicalize_iupac("Gb3Cer") == "Gal(a1-4)Gal(b1-4)Glc1Cer"
    assert canonicalize_iupac("nLc4Cer") == "Gal(b1-4)GlcNAc(b1-3)Gal(b1-4)Glc1Cer"
    assert canonicalize_iupac("cellobiose") == "Glc(b1-4)Glc"
    assert canonicalize_iupac("Gal-a") == "Gal"  # still Gal with an a-anomer, not the alpha-Gal epitope
    assert canonicalize_iupac("GalA") == "GalA"
    # Test branch ordering
    assert canonicalize_iupac("GalNAcβ1-4(NeuAcα2-3)GlcNAcβ1-3(NeuAcα2-3Galβ1-4GlcNAcβ1-6)Galβ1-4Glcol") == "Neu5Ac(a2-3)Gal(b1-4)GlcNAc(b1-6)[Neu5Ac(a2-3)[GalNAc(b1-4)]GlcNAc(b1-3)]Gal(b1-4)Glc-ol"
    assert canonicalize_iupac("Fucα1-2Galβ1-4GlcNAcβ1-3[NeuAcα2-3Galβ1-4(Fucα1-3)GlcNAcβ1-6]Galβ1-4GlcNAcβ1-3(Fucα1-2Galβ1-4GlcNAcβ1-6)Galβ1-4Glcol") == "Fuc(a1-2)Gal(b1-4)GlcNAc(b1-3)[Neu5Ac(a2-3)Gal(b1-4)[Fuc(a1-3)]GlcNAc(b1-6)]Gal(b1-4)GlcNAc(b1-3)[Fuc(a1-2)Gal(b1-4)GlcNAc(b1-6)]Gal(b1-4)Glc-ol"
    assert canonicalize_iupac("Gal(b1-4)GlcNAc(b1-2)Man(a1-3)[Gal(b1-4)GlcNAc(b1-2)Man(a1-6)][Xyl(b1-2)]Man(b1-4)GlcNAc(b1-4)[Fuc(a1-6)][Fuc(a1-3)]GlcNAc") == "Gal(b1-4)GlcNAc(b1-2)Man(a1-3)[Gal(b1-4)GlcNAc(b1-2)Man(a1-6)][Xyl(b1-2)]Man(b1-4)GlcNAc(b1-4)[Fuc(a1-3)][Fuc(a1-6)]GlcNAc"
    assert canonicalize_iupac("Gal(b1-4)GlcNAc(b1-2)[Gal(b1-4)GlcNAc(b1-6)]Man(a1-6)[Gal(b1-4)GlcNAc(b1-2)[Gal(b1-4)GlcNAc(b1-4)]Man(a1-3)]Man(b1-4)GlcNAc(b1-4)[Fuc(a1-6)]GlcNAc") == "Gal(b1-4)GlcNAc(b1-2)[Gal(b1-4)GlcNAc(b1-4)]Man(a1-3)[Gal(b1-4)GlcNAc(b1-2)[Gal(b1-4)GlcNAc(b1-6)]Man(a1-6)]Man(b1-4)GlcNAc(b1-4)[Fuc(a1-6)]GlcNAc"
    assert canonicalize_iupac("Galβ1–4GlcNAcβ1–2(Fucα1–3(Galβ1–4)GlcNAcβ1–4)Manα1–3(Galβ1–4GlcNAcβ1–2(Galβ1–4GlcNAcβ1–6)Manα1–6)Manβ1–4GlcNAcβ1–4GlcNAc") == "Gal(b1-4)GlcNAc(b1-2)[Fuc(a1-3)[Gal(b1-4)]GlcNAc(b1-4)]Man(a1-3)[Gal(b1-4)GlcNAc(b1-2)[Gal(b1-4)GlcNAc(b1-6)]Man(a1-6)]Man(b1-4)GlcNAc(b1-4)GlcNAc"
    assert canonicalize_iupac("Fuc(a1-3)[Gal(b1-4)]GlcNAc(b1-2)[GlcNAc(b1-4)]Man(a1-3)[Man(a1-3)[Man(a1-6)]Man(a1-6)]Man(b1-4)GlcNAc(b1-4)GlcNAc") == "Fuc(a1-3)[Gal(b1-4)]GlcNAc(b1-2)[GlcNAc(b1-4)]Man(a1-3)[Man(a1-3)[Man(a1-6)]Man(a1-6)]Man(b1-4)GlcNAc(b1-4)GlcNAc"
    assert canonicalize_iupac("Fuc(a1-3)[Gal(b1-4)]GlcNAc(b1-2)[Gal(b1-4)GlcNAc(b1-4)]Man(a1-3)[Man(a1-3)[Man(a1-6)]Man(a1-6)]Man(b1-4)GlcNAc(b1-4)GlcNAc") == "Fuc(a1-3)[Gal(b1-4)]GlcNAc(b1-2)[Gal(b1-4)GlcNAc(b1-4)]Man(a1-3)[Man(a1-3)[Man(a1-6)]Man(a1-6)]Man(b1-4)GlcNAc(b1-4)GlcNAc"
    assert canonicalize_iupac("GalNAc(b1-4)[Neu5Ac(a2-3)]Gal(b1-4)GlcNAc(b1-6)[Fuc(a1-2)[GalNAc(a1-3)]Gal(b1-3)]GalNAc") == "Neu5Ac(a2-3)[GalNAc(b1-4)]Gal(b1-4)GlcNAc(b1-6)[Fuc(a1-2)[GalNAc(a1-3)]Gal(b1-3)]GalNAc"
    assert canonicalize_iupac("Gal(b1-3)[Fuc(a1-4)]GlcNAc(b1-2)Man(a1-3)[Xyl(b1-2)][Gal(b1-3)[Fuc(a1-4)]GlcNAc(b1-2)Man(a1-6)]Man(b1-4)GlcNAc(b1-4)[Fuc(a1-3)]GlcNAc") == "Gal(b1-3)[Fuc(a1-4)]GlcNAc(b1-2)Man(a1-3)[Gal(b1-3)[Fuc(a1-4)]GlcNAc(b1-2)Man(a1-6)][Xyl(b1-2)]Man(b1-4)GlcNAc(b1-4)[Fuc(a1-3)]GlcNAc"
    assert canonicalize_iupac("Glc(?1-?)[Gal(?1-?)]2,5-Anhydro-Tal") == "Gal(?1-?)[Glc(?1-?)]2,5-Anhydro-Tal"
    assert canonicalize_iupac("Neu5Ac(a2-3)Gal(b1-4)GlcNAc(b1-2)Man(a1-3/6)[Neu5Ac(a2-6)Gal(b1-4)GlcNAc(b1-2)Man(a1-3/6)]Man(b1-4)GlcNAc(b1-4)GlcNAc") == "Neu5Ac(a2-3)Gal(b1-4)GlcNAc(b1-2)Man(a1-3/6)[Neu5Ac(a2-6)Gal(b1-4)GlcNAc(b1-2)Man(a1-3/6)]Man(b1-4)GlcNAc(b1-4)GlcNAc"
    assert canonicalize_iupac("Neu5Ac(a2-6)Gal(b1-4)GlcNAc(b1-2)Man(a1-3/6)[Neu5Ac(a2-3)Gal(b1-4)GlcNAc(b1-2)Man(a1-3/6)]Man(b1-4)GlcNAc(b1-4)GlcNAc") == "Neu5Ac(a2-3)Gal(b1-4)GlcNAc(b1-2)Man(a1-3/6)[Neu5Ac(a2-6)Gal(b1-4)GlcNAc(b1-2)Man(a1-3/6)]Man(b1-4)GlcNAc(b1-4)GlcNAc"
    assert canonicalize_iupac("{Fuc(a1-2/3/4)}{Neu5Ac(a2-3/6/8)}Neu5Ac(a2-3)[GalNAc(b1-4)]Gal(b1-4)GlcNAc(b1-3)Gal(b1-3)[GlcNAc(b1-6)]GalNAc") == "{Fuc(a1-2/3/4)}{Neu5Ac(a2-3/6/8)}Neu5Ac(a2-3)[GalNAc(b1-4)]Gal(b1-4)GlcNAc(b1-3)Gal(b1-3)[GlcNAc(b1-6)]GalNAc"
    assert canonicalize_iupac("GlcNAc(b1-2)Man(a1-3/6)[GlcNAc(b1-4)][Man(a1-3/6)]Man(b1-4)GlcNAc(b1-4)GlcNAc") == "GlcNAc(b1-2)Man(a1-3/6)[GlcNAc(b1-4)][Man(a1-3/6)]Man(b1-4)GlcNAc(b1-4)GlcNAc"
    # Identical arms that share as many open positions take one each
    assert canonicalize_iupac("Man(a1-3/6)[Man(a1-3/6)]Man(b1-4)GlcNAc(b1-4)GlcNAc") == "Man(a1-3)[Man(a1-6)]Man(b1-4)GlcNAc(b1-4)GlcNAc"
    assert canonicalize_iupac("GlcNAc(b1-2/4)[GlcNAc(b1-2/4)]Man(a1-3/6)[GlcNAc(b1-2)[GlcNAc(b1-4)]Man(a1-3/6)]Man(b1-4)GlcNAc(b1-4)GlcNAc") == "GlcNAc(b1-2)[GlcNAc(b1-4)]Man(a1-3)[GlcNAc(b1-2)[GlcNAc(b1-4)]Man(a1-6)]Man(b1-4)GlcNAc(b1-4)GlcNAc"  # the outer arms are only identical once the inner ones are placed
    assert canonicalize_iupac("{Neu5Ac(a2-3/6)}Gal(b1-4)GlcNAc(b1-2)Man(a1-3/6)[Gal(b1-4)GlcNAc(b1-2)Man(a1-3/6)]Man(b1-4)GlcNAc(b1-4)GlcNAc") == "{Neu5Ac(a2-3/6)}Gal(b1-4)GlcNAc(b1-2)Man(a1-3)[Gal(b1-4)GlcNAc(b1-2)Man(a1-6)]Man(b1-4)GlcNAc(b1-4)GlcNAc"
    assert canonicalize_iupac("Gal(b1-3/4)[Gal(b1-3/4)][Fuc(a1-3)]GlcNAc") == "Fuc(a1-3)[Gal(b1-3/4)][Gal(b1-3/4)]GlcNAc"  # position 3 is taken
    assert canonicalize_iupac("Neu5Ac(a2-?)[Neu5Ac(a2-?)]Gal(b1-3)GalNAc") == "Neu5Ac(a2-3/6)[Neu5Ac(a2-3/6)]Gal(b1-3)GalNAc"  # a2-3/6 is only the default for an unknown position
    # Test other nomenclatures
    assert canonicalize_iupac("Ac(1-2)aLFucpN(1-3)[Ac(1-2)]bDGlcpN(1-1)Subst // Subst = 2-(4-(hydroxymethyl)-1,3-dioxolan-2-yl)propane-1,3-diol = SMILES O{1}CC(C1OCC(CO)O1)CO") == "FucNAc(a1-3)GlcNAc1Substituent"
    assert canonicalize_iupac("aDMan(1-2)bDGlcp(1-1)Me") == "Man(a1-2)Glc1Me"
    assert canonicalize_iupac("aDGlcp(1-2)bDFruf") == "Glc(a1-2)Fruf"
    assert canonicalize_iupac("a-L-Fucp-(1->2)-b-D-Galp-(1->4)-b-D-GlcpNAc") == "Fuc(a1-2)Gal(b1-4)GlcNAc"
    assert canonicalize_iupac("-1)bDFruf(2-3)bDFruf(2-") == "Fruf(b2-3)Fruf(b2-1)Fruf"
    assert canonicalize_iupac("-1)[Ac(1-3)]bDFruf(2-3)bDFruf(2-") == "Fruf3Ac(b2-3)Fruf(b2-1)Fruf3Ac"
    assert canonicalize_iupac("-2)[aDGalp(1-3)]aDRhap(1-3)bDRhap(1-4)bDGlcp(1-") == "[Gal(a1-3)]D-Rha(a1-3)D-Rha(b1-4)Glc(b1-2)D-Rha"
    assert canonicalize_iupac("-2)aLRhap(1-3)[bDGlcp(1-2)]aLRhap(1-") == "Rha(a1-3)[Glc(b1-2)]Rha(a1-2)Rha"
    assert canonicalize_iupac("-3)[65%Ac(1-2)]bDRibf(1-2)bDRibf(1-6)bXKdof(2-") == "Ribf2Ac(b1-2)Ribf(b1-6)Kdof(b2-3)Ribf2Ac"
    assert canonicalize_iupac("-2)aLRhap(1-P-4)[Ac(1-2)]bDManpN(1-4)aDGlcp(1-") == "Rha1P(a1-4)ManNAc(b1-4)Glc(a1-2)Rha1P"
    assert canonicalize_iupac("-2)bDGlcpA(1-3)[%Ac(1-2)aL6dTalpN(1-4)bDGlcp(1-4),%Ac(1-2)]aLFucpN(1-") == "GlcA(b1-3)[L-6dTalNAc(a1-4)Glc(b1-4)]FucNAc(a1-2)GlcA"
    assert canonicalize_iupac("-3)aLRhap(1-2)aLRhap(1-5)[<<Ac(1-8)|Ac(1-7)>>]bXKdo(2-") == "Rha(a1-2)Rha(a1-5)Kdo7/8Ac(b2-3)Rha"
    assert canonicalize_iupac("-P-2)bDRibf(1-2)xDRib-ol(5-") == "Ribf(b1-2)Rib5P-ol(5-2)Ribf"
    assert canonicalize_iupac("-8)[%Ac(1-7),Ac(1-5)]aXNeup(2-") == "Neu5Ac7Ac(a2-8)Neu5Ac7Ac"
    assert canonicalize_iupac("bDGalp(1-4)bDGlcp(1-1)CER") == "Gal(b1-4)Glc1Cer"
    assert canonicalize_iupac("aDGlcpA") == "GlcA"
    assert canonicalize_iupac("aDGlcp(1-4)[Ac(1-3)]bDManpNA(1-1)Ac") == "Glc(a1-4)ManAN1Ac3Ac"
    assert canonicalize_iupac("Ac(1-5)aXNeup(2-3)bDGalp(1-3)[Ac(1-5)aXNeup(2-6),Ac(1-2)]aDGalpN(1-3)xDSer?") == "Neu5Ac(a2-3)Gal(b1-3)[Neu5Ac(a2-6)]GalNAc1Ser"
    assert canonicalize_iupac("-6)[x?Rib-ol(1-P-4),80%Ac(1-3),Ac(1-2)]aDGlcpN(1-4)[40%Ac(1-2)]aDGalp(1-3)bDGalp(1-4)bDGlcp(1-") == "[Rib1P-ol(1-4)]GlcNAc3Ac(a1-4)Gal2Ac(a1-3)Gal(b1-4)Glc(b1-6)GlcNAc3Ac"
    assert canonicalize_iupac("-6)bDGalf(1-1)xDMan-ol(6-P-3)[aDGlcp(1-2)]bDGalp(1-3)bDGalf(1-3)bDGlcp(1-") == "Galf(b1-1)Man6P-ol(6-3)[Glc(a1-2)]Gal(b1-3)Galf(b1-3)Glc(b1-6)Galf"
    assert canonicalize_iupac("-6)aDGlcp(1-6)aDGlcp(1-6)[aDGlcp(1-6)/aDGlcp(1-4)/n=?/aDGlcp(1-4)]aDGlcp(1-6)aDGlcp(1-") == "Glc(a1-6)Glc(a1-6)[Glc(a1-6)Glc(a1-4)Glc(a1-4)]Glc(a1-6)Glc(a1-6)Glc"
    for glycan, canonical in [("Xluf(b2-3)D-Fuc(a1-3)Xluf", "Xulf(b2-3)D-Fuc(a1-3)Xulf"), ("[Xluf(b2-2)]D-Rha(a1-3)D-Rha", "[Xulf(b2-2)]D-Rha(a1-3)D-Rha"), ("Xluf1Me(b2-4)Xyl", "Xulf1Me(b2-4)Xyl"), ("Xluf", "Xulf"), ("Xlu", "Xul")]:  # xylulose is IUPAC's Xul; glycowork's name up to 1.12, Xlu, is still read
        assert canonicalize_iupac(glycan) == canonicalize_iupac(canonical) == canonical
    assert glycan_to_composition("Xulf(b2-3)D-Fuc(a1-3)Xulf") == {'Pen': 2, 'dHex': 1} and smiles_to_iupac(glycan_to_smiles("Xulf(b2-3)D-Fuc(a1-3)Xulf")) == "Xulf(b2-3)D-Fuc(a1-3)Xulf"
    assert canonicalize_iupac("bDGlcp(1-3)/bDGlcpA(1-4)bDGlcp(1-3)/n=1-2/bDGlcpA(1-4)bDGlcp") == "Glc(b1-3)GlcA(b1-4)Glc(b1-3)GlcA(b1-4)Glc"
    assert canonicalize_iupac("Ac(1-5)aXNeup(2-6)[Ac(1-2)]bDGalpN(1-4)bDGalp(1-4)bDGlcp") == "Neu5Ac(a2-6)GalNAc(b1-4)Gal(b1-4)Glc"
    assert canonicalize_iupac("Ac(1-2)[xXEt?N(1-P-6)]bDGlcpN(1-3)bDManp(1-4)bDGlcp") == "GlcNAc6PEtN(b1-3)Man(b1-4)Glc"
    assert canonicalize_iupac("-4)[S-2)]aD3,6anhGalp(1-3)[S-2)]bDGalp(1-") == "3,6-Anhydro-Gal2S(a1-3)Gal2S(b1-4)3,6-Anhydro-Gal2S"
    assert canonicalize_iupac("aDGlcp(1-4)bDGlcp(1-3)bDGalp(1-3)[Ac(1-2)]bDGlcpN(1-3)[P-4),Ac(1-2),P-1)]aDGlcpN") == "Glc(a1-4)Glc(b1-3)Gal(b1-3)GlcNAc(b1-3)GlcNAc1P4P"
    assert canonicalize_iupac("Ac(1-2)aDGalpN(1-3)[Ac(1-2)]aDGlcpN(1-3)[xDLys?(1-6)]aDGalpA") == "GalNAc(a1-3)GlcNAc(a1-3)GalA6Lys"
    assert canonicalize_iupac("Ac(1-4)aDFucp(1-3)xXMyricetin?") == "D-Fuc1Myricetin4Ac"
    assert canonicalize_iupac("-4)bDGlcp(1-4)[xRPyr?(2-4:2-6)bDManp(1-4)bDGlcpA(1-2)[Ac(1-6)]aDManp(1-3)]bDGlcp(1-") == "Glc(b1-4)[Man4Pyr6Pyr(b1-4)GlcA(b1-2)Man6Ac(a1-3)]Glc(b1-4)Glc"
    assert canonicalize_iupac("lXGc?(1-5)[Ac(1-5)aXNeup(2-8)]aXNeup(2-3)bDGalp(1-3)[Ac(1-2)]bDGalpN(1-4)bDGalp(1-4)bDGlcp") == "Neu5Ac(a2-8)Neu5Gc(a2-3)Gal(b1-3)GalNAc(b1-4)Gal(b1-4)Glc"
    assert canonicalize_iupac("aLFucp(1-3)[bLFucp(1-3)[S-6),Ac(1-2)]aDGlcpN(1-2)[S-3)]aDGalp(1-4)[Ac(1-5)]bXNeup(2-3)[S-6)]bDGlcp(1-4)[S-3)]bDGalp(1-4)]aLFucp(1-1)Me") == "Fuc(b1-3)GlcNAc6S(a1-2)Gal3S(a1-4)Neu5Ac(b2-3)Glc6S(b1-4)Gal3S(b1-4)[Fuc(a1-3)]Fuc1Me"
    assert canonicalize_iupac("S-3)bDGlcpA(1-3)bDGalp(1-4)[Ac(1-2)]bDGlcpN(1-3)bDGalp(1-4)bDGlcp") == "GlcA3S(b1-3)Gal(b1-4)GlcNAc(b1-3)Gal(b1-4)Glc"
    assert canonicalize_iupac("aDGlcp(1-4)bDGlcp(1-3)bDGalp(1-3)[Ac(1-2)]bDGlcpN(1-3)[xXCho?(1-4),Ac(1-2),P-1)]aDGlcpN") == "Glc(a1-4)Glc(b1-3)Gal(b1-3)GlcNAc(b1-3)GlcNAc1P4Cho"
    assert canonicalize_iupac("bDFucp(1-4)[S-3)]bDGalp(1-2)[Ac(1-2)]bDGlcpN(1-3)aDGalp(1-3)[bDXylp(1-4)]bDXylp") == "D-Fuc(b1-4)Gal3S(b1-?)GlcNAc(b1-3)Gal(a1-3)[Xyl(b1-4)]Xyl"
    assert canonicalize_iupac("%aXKdop(2-4)[xXEtN(1-P-7)]aXKdop(2-4)[aDGlcp(1-2)aDGlcp(1-2)[Ac(1-2)aDGlcpN(1-3)]aDGalp(1-3)aDGlcp(1-3)[aDGlcpN(1-7)aXLDmanHepp(1-7),%P-4)]aXLDmanHepp(1-3)[xXEtN(1-%P-%P-4)]aXLDmanHepp(1-5)]aXKdop") == "Glc(a1-2)Glc(a1-2)[GlcNAc(a1-3)]Gal(a1-3)Glc(a1-3)[GlcN(a1-7)LDManHep(a1-7)]LDManHep4P(a1-3)LDManHep4PPEtN(a1-5)[Kdo(a2-4)Kdo7PEtN(a2-4)]Kdo"
    assert canonicalize_iupac("DManpa1-6DManpb1-4DGlcpNAcb1-4[LFucpa1-6]DGlcpNAcb1-OH") == "Man(a1-6)Man(b1-4)GlcNAc(b1-4)[Fuc(a1-6)]GlcNAc"
    assert canonicalize_iupac("Neup5Aca2-3DGalpb1-4DGlcpNAcb1-3DGalpb1-3DGalpb1-4DGlcpb1-OH") == "Neu5Ac(a2-3)Gal(b1-4)GlcNAc(b1-3)Gal(b1-3)Gal(b1-4)Glc"
    assert canonicalize_iupac("DGalp[6S]b1-3DGalpNAca1-OH") == "Gal6S(b1-3)GalNAc"
    assert canonicalize_iupac("DGalpNAcb1-4[LFucpa1-3]DGlcpNAc[6PC]b1-2DManpa1-3[DManpa1-6]DManpb1-4DGlcpNAcb1-4[LFucpa1-6]DGlcpNAc") == "Fuc(a1-3)[GalNAc(b1-4)]GlcNAc6PCho(b1-2)Man(a1-3)[Man(a1-6)]Man(b1-4)GlcNAc(b1-4)[Fuc(a1-6)]GlcNAc"
    assert canonicalize_iupac("DKDNpa2-3DGalpb1-3DGlcpNAc") == "Kdn(a2-3)Gal(b1-3)GlcNAc"
    assert canonicalize_iupac("DGalp[3S,6S]b1-4DGlcpNAca1-OH") == "Gal3S6S(b1-4)GlcNAc"
    assert canonicalize_iupac("DGalpa1-2[DManpa1-3DRhapa1-3][LRhap[2Me,3Me]a1-2[DArapb1-3]LRhapb1-4DXylpb1-4]LFucpa1-3[DXylpb1-4]DGlcpa1-OH") == "Rha2Me3Me(a1-2)[D-Ara(b1-3)]Rha(b1-4)Xyl(b1-4)[Man(a1-3)D-Rha(a1-3)][Gal(a1-2)]Fuc(a1-3)[Xyl(b1-4)]Glc"
    assert canonicalize_iupac("DGlcpAb1-4DGlcpNAca1-4DGlcpA[2S]b1-4DGlcpNAc") == "GlcA(b1-4)GlcNAc(a1-4)GlcA2S(b1-4)GlcNAc"
    assert canonicalize_iupac("DManpa1-2DGlcpA[4Me]b1-4DGalpAa1-4DGlcpAb1-4DGlcp") == "Man(a1-2)GlcA4Me(b1-4)GalA(a1-4)GlcA(b1-4)Glc"
    assert canonicalize_iupac("DNeup5Ac[9A]a2-3DGalpb1-4[LFucpa1-3]DGlcpNAc") == "Neu5Ac9Ac(a2-3)Gal(b1-4)[Fuc(a1-3)]GlcNAc"
    assert canonicalize_iupac("DGlcpNAcb1-2[DGlcpa1-3]LRhapa1-2LRhapa1-3LRhap[2A]a1-OH") == "GlcNAc(b1-2)[Glc(a1-3)]Rha(a1-2)Rha(a1-3)Rha2Ac"
    assert canonicalize_iupac("S-2)[S-4)]aLFucp(1-4)[S-2)]aLFucp") == "Fuc2S4S(a1-4)Fuc2S"
    assert canonicalize_iupac("LDmanpHepa1-OME") == "LDManHep1Me"
    assert canonicalize_iupac("LDmanpHepa1-3LDmanpHepa1-OH") == "LDManHep(a1-3)LDManHep"
    assert canonicalize_iupac("DGlcpa1-4[LDmanpHepa1-6]DGlcpb1-OH") == "Glc(a1-4)[LDManHep(a1-6)]Glc"
    assert canonicalize_iupac("DGalp[4Ac,2S,3Me]b1-OH") == "Gal2S3Me4Ac"  # GLYCAM-Web writes acetyl as Ac, older sequences as A
    # ...and glycan_to_glycam writes it, with the reducing end as GLYCAM-Web builds it
    assert glycan_to_glycam("Man(a1-3)[Man(a1-6)]Man(b1-4)GlcNAc(b1-4)[Fuc(a1-6)]GlcNAc") == "DManpa1-3[DManpa1-6]DManpb1-4DGlcpNAcb1-4[LFucpa1-6]DGlcpNAcb1-OH"
    assert glycan_to_glycam("Neu5Ac9Ac(a2-6)Gal(b1-3)GalNAc", reducing_anomer = 'a') == "DNeup5Ac[9Ac]a2-6DGalpb1-3DGalpNAca1-OH"
    assert glycan_to_glycam("Kdn(a2-3)Gal4S6S(b1-4)Glc1Me") == "DKDNpa2-3DGalp[4S,6S]b1-4DGlcpb1-OME"
    assert glycan_to_glycam("Neu5Ac(a2-8)Neu5Ac") == "DNeup5Aca2-8DNeup5Acb2-OH"
    for glycan in ["Man(a1-3)[Man(a1-6)]Man(b1-4)GlcNAc(b1-4)[Fuc(a1-6)]GlcNAc", "Neu5Ac9Ac(a2-6)Gal(b1-3)GalNAc", "Kdn(a2-3)Gal4S6S(b1-4)Glc1Me", "IdoA2S(a1-4)GlcNS6S",
                   "Fuc2Me4Ac(a1-2)Galf(b1-3)Araf", "L-Gal(b1-4)D-Rha",
                   "Gal(a1-6)Glc(a1-2)Fru", "Fru(b2-1)Fru(b2-6)Glc", "Glc6Ac(a1-2)Fru1Ac", "Fruf(b2-1)Fru",  # pyranose ketoses (DFrupb2-...)
                   "Neu1Me5Ac(a2-3)Gal(b1-4)Glc", "Neu4Me5Ac9Me(a2-3)Gal(b1-4)Glc", "Neu4Ac5Gc(a2-8)Neu4Ac5Gc",  # sialic acid derivatives in positional order
                   "Fruf(b2-2)Neu1Me5Ac", "Neu5Ac(a2-3)Neu2Me5Ac", "Gal(b1-4)Glc1Me2Ac"]:  # a methyl ester (Neu1Me5Ac) vs a methyl glycoside on the anomeric carbon
        assert canonicalize_iupac(glycan_to_glycam(glycan)) == glycan
    assert glycan_to_glycam("Fruf(b2-2)Neu1Me5Ac") == "DFrufb2-2DNeup5Ac[1Me]b2-OH"
    assert canonicalize_iupac("DGlcpa1-2DFrupb2-OH") == "Glc(a1-2)Fru"
    assert canonicalize_iupac("DNeup5Gc[9Me]a2-11DNeup5Gca2-6DGlcpb1-OH") == "Neu5Gc9Me(a2-11)Neu5Gc(a2-6)Glc"  # a two-digit acceptor
    assert canonicalize_iupac("DGlcpNAcb1-?DGalpb1-OH") == "GlcNAc(b1-?)Gal"
    for glycan in ["Gal(b1-3/4)GlcNAc", "Gal(?1-4)GlcNAc", "{Fuc(a1-?)}Gal(b1-4)GlcNAc", "Man6P(a1-2)Man", "Gal(b1-3)GalNAc-ol", "Gal(b1-4)Glc1Cer"]:
        with pytest.raises(ValueError):
            glycan_to_glycam(glycan)
    with pytest.raises(ValueError):
        glycan_to_glycam("Gal(b1-4)Glc", reducing_anomer = 'beta')
    assert canonicalize_iupac("NNb3Ab;") == "Neu5Ac(b2-3)Gal"
    assert canonicalize_iupac("NJa6Ab4GNb;") == "Neu5Gc(a2-6)Gal(b1-4)GlcNAc"
    assert canonicalize_iupac("Ma3(M[6P]a6)Ma6(Ma3)Mb4GNb4GN") == "Man(a1-3)[Man6P(a1-6)]Man(a1-6)[Man(a1-3)]Man(b1-4)GlcNAc(b1-4)GlcNAc"
    assert canonicalize_iupac("Ab4(GNb4GNb3)(Ab4(Fa3)GNb6)Ab4Gb") == "GlcNAc(b1-4)GlcNAc(b1-3)[Fuc(a1-3)[Gal(b1-4)]GlcNAc(b1-6)][Gal(b1-4)]Gal(b1-4)Glc"
    assert canonicalize_iupac("Ab3ANb4(NNa3)Ab4Gb") == "Gal(b1-3)GalNAc(b1-4)[Neu5Ac(a2-3)]Gal(b1-4)Glc"
    assert canonicalize_iupac("A[2P]b3Gb") == "Gal2P(b1-3)Glc"
    assert canonicalize_iupac("GNb2Ma3(GNb2M[6P]a6)Mb4GNb4GNb") == "GlcNAc(b1-2)Man(a1-3)[GlcNAc(b1-2)Man6P(a1-6)]Man(b1-4)GlcNAc(b1-4)GlcNAc"
    assert canonicalize_iupac("Ma3(Ma6)Mb4GNb4GN;") == "Man(a1-3)[Man(a1-6)]Man(b1-4)GlcNAc(b1-4)GlcNAc"
    assert canonicalize_iupac("GNb2Ma3(Ab4GNb2Ma6)Mb4GNb4(Fa6)GNb;") == "Gal(b1-4)GlcNAc(b1-2)Man(a1-6)[GlcNAc(b1-2)Man(a1-3)]Man(b1-4)GlcNAc(b1-4)[Fuc(a1-6)]GlcNAc"
    assert canonicalize_iupac("01Y41Y41M(31M21M21M)61M(31M21M)61M21M") == "Man(a1-2)Man(a1-2)Man(a1-3)[Man(a1-2)Man(a1-3)[Man(a1-2)Man(a1-6)]Man(a1-6)]Man(b1-4)GlcNAc(b1-4)GlcNAc"
    assert canonicalize_iupac("01Y41Y41M(31M21M21M31G)61M(31M21M)61M") == "Glc(a1-3)Man(a1-2)Man(a1-2)Man(a1-3)[Man(a1-2)Man(a1-3)[Man(a1-6)]Man(a1-6)]Man(b1-4)GlcNAc(b1-4)GlcNAc"
    assert canonicalize_iupac("01Y(61F)41Y41M(31M21Y41L32S)61M21Y41L32S") == "Neu5Ac(a2-3)Gal(b1-4)GlcNAc(b1-2)Man(a1-3)[Neu5Ac(a2-3)Gal(b1-4)GlcNAc(b1-2)Man(a1-6)]Man(b1-4)GlcNAc(b1-4)[Fuc(a1-6)]GlcNAc"
    assert canonicalize_iupac("01Y41Y41M(31M21Y41V)61M21Y41L21F") == "Fuc(a1-2)Gal(b1-4)GlcNAc(b1-2)Man(a1-6)[GalNAc(b1-4)GlcNAc(b1-2)Man(a1-3)]Man(b1-4)GlcNAc(b1-4)GlcNAc"
    assert canonicalize_iupac("0dHex(?1-?)[Hex(?1-?)]HexNAc(?1-?)Hex(?1-?)HexNAc") == "0dHex(?1-?)[Hex(?1-?)]HexNAc(?1-?)Hex(?1-?)HexNAc"
    assert canonicalize_iupac("a-D-Manp-(1-2)-a-D-Glcp1OMe") == "Man(a1-2)Glc1Me"
    assert canonicalize_iupac("b-L-Fucp-(1-2)-b-L-Galp1OMe") == "Fuc(b1-2)L-Gal1Me"
    assert canonicalize_iupac("a-D-Kdop-(2-8)-a-D-Kdop-(2-4)-a-D-Kdop-(2-6)-b-D-GlcpN-(1-6)-a-D-GlcpN1PO4") == "Kdo(a2-8)Kdo(a2-4)Kdo(a2-6)GlcN(b1-6)GlcN1P"
    assert canonicalize_iupac("a-D-Manp-(1-3)-b-D-Manp") == "Man(a1-3)Man"
    assert canonicalize_iupac("β-D-Galp-(1→4)-β-D-GlcpNAc-(1→") == "Gal(b1-4)GlcNAc"
    assert canonicalize_iupac("β-L-Galp-(1→4)-β-D-GlcpNAc-(1→") == "L-Gal(b1-4)GlcNAc"
    assert canonicalize_iupac("α-D-Neup5Ac-(2→3)-β-D-Galp-(1→4)-β-D-GlcpNAc-(1→") == "Neu5Ac(a2-3)Gal(b1-4)GlcNAc"
    assert canonicalize_iupac("α-D-Manp-(1→3)[α-D-Manp-(1→6)]-β-D-Manp-(1→4)-β-D-GlcpNAc-(1→4)-β-D-GlcpNAc-(1→") == "Man(a1-3)[Man(a1-6)]Man(b1-4)GlcNAc(b1-4)GlcNAc"
    assert canonicalize_iupac("α-Neup5Ac-(2→3)-β-D-Galp-(1→4)-β-D-Glcp") == "Neu5Ac(a2-3)Gal(b1-4)Glc"
    assert canonicalize_iupac("α-Neup5Ac-(2→8)-α-Neup5Ac-(2→3)-β-D-Galp-(1→4)-β-D-Glcp") == "Neu5Ac(a2-8)Neu5Ac(a2-3)Gal(b1-4)Glc"
    assert canonicalize_iupac("α-D-Galp-(1→6)-α-D-Glcp-(1↔2)-β-D-Fruf") == "Gal(a1-6)Glc(a1-2)Fruf"
    assert canonicalize_iupac("M3") == "Man(a1-3)[Man(a1-6)]Man(b1-4)GlcNAc(b1-4)GlcNAc"
    assert canonicalize_iupac("Bi") == "Man(a1-3)[GlcNAc(b1-4)][Man(a1-6)]Man(b1-4)GlcNAc(b1-4)GlcNAc"
    assert canonicalize_iupac("FA4G3F2") == "Fuc(a1-3/4)[Gal(b1-3/4)]GlcNAc(b1-?)[Fuc(a1-3/4)[Gal(b1-3/4)]GlcNAc(b1-?)]Man(a1-3/6)[Gal(b1-3/4)GlcNAc(b1-?)[GlcNAc(b1-?)]Man(a1-3/6)]Man(b1-4)GlcNAc(b1-4)[Fuc(a1-6)]GlcNAc"
    assert canonicalize_iupac("A4G4") == "Gal(b1-3/4)GlcNAc(b1-?)[Gal(b1-3/4)GlcNAc(b1-?)]Man(a1-3)[Gal(b1-3/4)GlcNAc(b1-?)[Gal(b1-3/4)GlcNAc(b1-?)]Man(a1-6)]Man(b1-4)GlcNAc(b1-4)GlcNAc"
    assert canonicalize_iupac("FA4G3") == "Gal(b1-3/4)GlcNAc(b1-?)[Gal(b1-3/4)GlcNAc(b1-?)]Man(a1-3/6)[Gal(b1-3/4)GlcNAc(b1-?)[GlcNAc(b1-?)]Man(a1-3/6)]Man(b1-4)GlcNAc(b1-4)[Fuc(a1-6)]GlcNAc"
    assert canonicalize_iupac("FA2BiG2") == "Gal(b1-3/4)GlcNAc(b1-2)Man(a1-3)[Gal(b1-3/4)GlcNAc(b1-2)Man(a1-6)][GlcNAc(b1-4)]Man(b1-4)GlcNAc(b1-4)[Fuc(a1-6)]GlcNAc"
    assert canonicalize_iupac("F(3)XA2") == "GlcNAc(b1-2)Man(a1-3)[GlcNAc(b1-2)Man(a1-6)][Xyl(b1-2)]Man(b1-4)GlcNAc(b1-4)[Fuc(a1-3)]GlcNAc"
    assert canonicalize_iupac("F(6)A2G(4)1Sg(6)1") == "Neu5Gc(a2-6)Gal(b1-4)GlcNAc(b1-2)Man(a1-3/6)[GlcNAc(b1-2)Man(a1-3/6)]Man(b1-4)GlcNAc(b1-4)[Fuc(a1-6)]GlcNAc"
    assert canonicalize_iupac("FA3F1G3S[3,3]2") == "Neu5Ac(a2-3)Gal(b1-3/4)[Fuc(a1-3/4)]GlcNAc(b1-?)[Gal(b1-3/4)GlcNAc(b1-?)]Man(a1-3/6)[Neu5Ac(a2-3)Gal(b1-3/4)GlcNAc(b1-2)Man(a1-3/6)]Man(b1-4)GlcNAc(b1-4)[Fuc(a1-6)]GlcNAc"
    assert canonicalize_iupac("A2G2S2(2,3)") == "Neu5Ac(a2-3)Gal(b1-3/4)GlcNAc(b1-2)Man(a1-3)[Neu5Ac(a2-3)Gal(b1-3/4)GlcNAc(b1-2)Man(a1-6)]Man(b1-4)GlcNAc(b1-4)GlcNAc"
    assert canonicalize_iupac("F(6)A2G(4)2S(6)2") == "Neu5Ac(a2-6)Gal(b1-4)GlcNAc(b1-2)Man(a1-3)[Neu5Ac(a2-6)Gal(b1-4)GlcNAc(b1-2)Man(a1-6)]Man(b1-4)GlcNAc(b1-4)[Fuc(a1-6)]GlcNAc"
    assert canonicalize_iupac("FA2G2Ga2") == "Gal(a1-?)Gal(b1-3/4)GlcNAc(b1-2)Man(a1-3)[Gal(a1-?)Gal(b1-3/4)GlcNAc(b1-2)Man(a1-6)]Man(b1-4)GlcNAc(b1-4)[Fuc(a1-6)]GlcNAc"
    assert canonicalize_iupac("FA2G(4)2S(3)2") == "Neu5Ac(a2-3)Gal(b1-4)GlcNAc(b1-2)Man(a1-3)[Neu5Ac(a2-3)Gal(b1-4)GlcNAc(b1-2)Man(a1-6)]Man(b1-4)GlcNAc(b1-4)[Fuc(a1-6)]GlcNAc"
    assert canonicalize_iupac("FA4G3S1B") == "Neu5Ac(a2-3/6)Gal(b1-3/4)GlcNAc(b1-?)[Gal(b1-3/4)GlcNAc(b1-?)]Man(a1-3/6)[Gal(b1-3/4)GlcNAc(b1-?)[GlcNAc(b1-?)]Man(a1-3/6)][GlcNAc(b1-4)]Man(b1-4)GlcNAc(b1-4)[Fuc(a1-6)]GlcNAc"
    assert canonicalize_iupac("A2G1G[SO4-2]1S1") == "Neu5Ac(a2-3/6)GalOS(b1-3/4)GlcNAc(b1-2)Man(a1-3/6)[GlcNAc(b1-2)Man(a1-3/6)]Man(b1-4)GlcNAc(b1-4)GlcNAc"
    assert canonicalize_iupac('A2[6]G1') == 'Gal(b1-3/4)GlcNAc(b1-2)Man(a1-6)[GlcNAc(b1-2)Man(a1-3)]Man(b1-4)GlcNAc(b1-4)GlcNAc'
    assert canonicalize_iupac('A2B[3]G1') == 'Gal(b1-3/4)GlcNAc(b1-2)Man(a1-3)[GlcNAc(b1-2)Man(a1-6)][GlcNAc(b1-4)]Man(b1-4)GlcNAc(b1-4)GlcNAc'
    assert canonicalize_iupac('F(6)A2[6]G(4)1Sg(6)1') == 'Neu5Gc(a2-6)Gal(b1-4)GlcNAc(b1-2)Man(a1-6)[GlcNAc(b1-2)Man(a1-3)]Man(b1-4)GlcNAc(b1-4)[Fuc(a1-6)]GlcNAc'
    assert canonicalize_iupac("F(6)A2G(4)2S(3,3)2") == "Neu5Ac(a2-3)Gal(b1-4)GlcNAc(b1-2)Man(a1-3)[Neu5Ac(a2-3)Gal(b1-4)GlcNAc(b1-2)Man(a1-6)]Man(b1-4)GlcNAc(b1-4)[Fuc(a1-6)]GlcNAc"
    assert canonicalize_iupac("M5A1G1S1") == "Neu5Ac(a2-3/6)Gal(b1-3/4)GlcNAc(b1-2)Man(a1-3)[Man(a1-3)[Man(a1-6)]Man(a1-6)]Man(b1-4)GlcNAc(b1-4)GlcNAc"
    assert canonicalize_iupac("FM4A1G1S(3)1") == "Neu5Ac(a2-3)Gal(b1-3/4)GlcNAc(b1-2)Man(a1-3)[Man(a1-3/6)Man(a1-6)]Man(b1-4)GlcNAc(b1-4)[Fuc(a1-6)]GlcNAc"
    assert canonicalize_iupac("M6A1G1S1") == "{Man(a1-2/3/6)}Neu5Ac(a2-3/6)Gal(b1-3/4)GlcNAc(b1-2)Man(a1-3)[Man(a1-3)[Man(a1-6)]Man(a1-6)]Man(b1-4)GlcNAc(b1-4)GlcNAc"
    assert canonicalize_iupac("A2G2Gal2") == "Gal(?1-?)Gal(b1-3/4)GlcNAc(b1-2)Man(a1-3)[Gal(?1-?)Gal(b1-3/4)GlcNAc(b1-2)Man(a1-6)]Man(b1-4)GlcNAc(b1-4)GlcNAc"
    assert canonicalize_iupac("A2G2S(3,8)2") == "Neu5Ac(a2-8)Neu5Ac(a2-3)Gal(b1-3/4)GlcNAc(b1-2)Man(a1-3/6)[Gal(b1-3/4)GlcNAc(b1-2)Man(a1-3/6)]Man(b1-4)GlcNAc(b1-4)GlcNAc"
    assert canonicalize_iupac("A2BG1S(3,6,8)3") == "Neu5Ac(a2-8)Neu5Ac(a2-3)Gal(b1-3/4)GlcNAc(b1-2)Man(a1-3/6)[Neu5Ac(a2-6)GlcNAc(b1-2)Man(a1-3/6)][GlcNAc(b1-4)]Man(b1-4)GlcNAc(b1-4)GlcNAc"
    assert canonicalize_iupac("A2G2S(Ac)2") == "Neu5AcOAc(a2-3/6)Gal(b1-3/4)GlcNAc(b1-2)Man(a1-3)[Neu5AcOAc(a2-3/6)Gal(b1-3/4)GlcNAc(b1-2)Man(a1-6)]Man(b1-4)GlcNAc(b1-4)GlcNAc"
    with pytest.raises(ValueError, match = "Mismatching parentheses"):  # no Oxford name (no Man12), and no glycan with a stray ')'
        canonicalize_iupac('M12d21)XYZ')
    assert canonicalize_iupac('Man9GlcNAc2') == "Man(a1-2)Man(a1-2)Man(a1-3)[Man(a1-2)Man(a1-3)[Man(a1-2)Man(a1-6)]Man(a1-6)]Man(b1-4)GlcNAc(b1-4)GlcNAc"
    assert canonicalize_iupac('D0H0') == 'L-4dThrHexA4en(?1-?)GlcN'
    assert canonicalize_iupac('D2S9') == 'L-4dThrHexA4en2S(?1-?)GlcNS3S6S'
    assert canonicalize_iupac('D2a4') == 'L-4dThrHexA4en2S(?1-?)GalNAc4S'
    assert canonicalize_iupac('ΔUA2S-GlcNS6S') == 'L-4dThrHexA4en2S(a1-?)GlcNS6S'
    assert canonicalize_iupac('ΔUA(β1-3)GalNAc4S') == 'L-4dThrHexA4en(a1-3)GalNAc4S'  # written after the GlcA it came from; the same C1 is α in the L-threo name
    assert canonicalize_iupac('∆HexA(1-4)GlcNAc(a1-4)GlcA(b1-4)GlcNAc') == 'L-4dThrHexA4en(a1-4)GlcNAc(a1-4)GlcA(b1-4)GlcNAc'
    assert canonicalize_iupac('ΔUAp(2S)-(1→4)-GlcNS') == 'L-4dThrHexA4en2S(a1-4)GlcNS'
    assert canonicalize_iupac('dUA-GlcNAc') == 'L-4dThrHexA4en(a1-?)GlcNAc'
    assert round(glycan_to_mass(canonicalize_iupac('ΔUA2S-GlcNS6S')), 4) == round(glycan_to_mass('L-4dThrHexA4en2S(a1-4)GlcNS6S'), 4)
    assert canonicalize_iupac('ΔUA(2S)-(1→4)-GlcNS(6S)') == 'L-4dThrHexA4en2S(a1-4)GlcNS6S'
    assert canonicalize_iupac('ΔUAa1-4GlcNS6Sa1-4IdoA2S') == 'L-4dThrHexA4en(a1-4)GlcNS6S(a1-4)IdoA2S'
    assert canonicalize_iupac('ΔUA2S-GlcNS6S-IdoA2S-GlcNS6S') == 'L-4dThrHexA4en2S(a1-?)GlcNS6S(?1-?)IdoA2S(?1-?)GlcNS6S'
    assert canonicalize_iupac('Glc(b1-4)L-4dThrHexA4en(b1-4)Kdo') == 'Glc(b1-4)L-4dThrHexA4en(b1-4)Kdo'  # only the shorthand sets the anomer
    assert canonicalize_iupac('GlcA2S-GlcNS6S') == 'GlcA2S(?1-?)GlcNS6S'  # a chain of residues, not Oxford's A2S
    assert canonicalize_iupac('GlcNS6S-GlcA-GlcNS3S6S-IdoA2S-GlcNS6S-OMe') == 'GlcNS6S(?1-?)GlcA(?1-?)GlcNS3S6S(?1-?)IdoA2S(?1-?)GlcNS6S'  # fondaparinux as the field writes it
    assert canonicalize_iupac('Kdo-Kdo') == 'Kdo(?1-?)Kdo'
    assert canonicalize_iupac('IdoA(2S)-GlcNS(3S,6S)') == 'IdoA2S(?1-?)GlcNS3S6S'
    assert canonicalize_iupac('Gal(6S)b1-4GlcNAc') == 'Gal6S(b1-4)GlcNAc'
    assert canonicalize_iupac('Man(6P)a1-2Man') == 'Man6P(a1-2)Man'
    assert canonicalize_iupac('GlcA-(1→3)-GalNAc') == 'GlcA(?1-3)GalNAc'
    assert canonicalize_iupac('Gal-(1→4)-[Fuc-(1→3)-]GlcNAc') == 'Fuc(a1-3)[Gal(?1-4)]GlcNAc'
    assert canonicalize_iupac('Man-(1→3)-[Man-(1→6)]-Man-(1→4)-GlcNAc') == 'Man(?1-3)[Man(?1-6)]Man(?1-4)GlcNAc'
    assert canonicalize_iupac('HexNAc-(1→3/4)-Gal') == 'HexNAc(?1-3/4)Gal'
    assert canonicalize_iupac('IdoA2S-(1→4)-2,5-Anhydro-Man6S') == 'IdoA2S(?1-4)2,5-Anhydro-Man6S'
    assert canonicalize_iupac('Gal(b1-3)GalNAc6S-Sp8') == 'Gal(b1-3)GalNAc6S'
    assert canonicalize_iupac('GlcUAb1-3GlcNAc') == 'GlcA(b1-3)GlcNAc'
    assert round(glycan_to_mass(canonicalize_iupac('D2S9')), 4) == 656.9282
    assert canonicalize_iupac("M4") == "Man(a1-2/3/6)Man(a1-3/6)[Man(a1-3/6)]Man(b1-4)GlcNAc(b1-4)GlcNAc"
    assert canonicalize_iupac("man 4") == "Man(a1-2/3/6)Man(a1-3/6)[Man(a1-3/6)]Man(b1-4)GlcNAc(b1-4)GlcNAc"
    assert canonicalize_iupac('m7') == '{Man(a1-2/3/6)}{Man(a1-2/3/6)}{Man(a1-2/3/6)}{Man(a1-2/3/6)}Man(a1-3)[Man(a1-6)]Man(b1-4)GlcNAc(b1-4)GlcNAc'
    assert canonicalize_iupac('Man-7') == '{Man(a1-2/3/6)}{Man(a1-2/3/6)}{Man(a1-2/3/6)}{Man(a1-2/3/6)}Man(a1-3)[Man(a1-6)]Man(b1-4)GlcNAc(b1-4)GlcNAc'
    assert canonicalize_iupac('Man7') == '{Man(a1-2/3/6)}{Man(a1-2/3/6)}{Man(a1-2/3/6)}{Man(a1-2/3/6)}Man(a1-3)[Man(a1-6)]Man(b1-4)GlcNAc(b1-4)GlcNAc'
    assert canonicalize_iupac("(Hex)3 (HexNAc)1 (NeuAc)1 + (Man)3(GlcNAc)2") == "{Neu5Ac(a2-3/6)}{Hex(?1-?)}{Hex(?1-?)}{Hex(?1-?)}{HexNAc(?1-?)}Man(a1-3)[Man(a1-6)]Man(b1-4)GlcNAc(b1-4)GlcNAc"
    assert canonicalize_iupac("(Hex)2 (HexNAc)3 (Deoxyhexose)1 (NeuAc)2 + (Man)3(GlcNAc)2") == "{Neu5Ac(a2-3/6)}{Neu5Ac(a2-3/6)}{Fuc(a1-?)}{Hex(?1-?)}{Hex(?1-?)}{HexNAc(?1-?)}{HexNAc(?1-?)}{HexNAc(?1-?)}Man(a1-3)[Man(a1-6)]Man(b1-4)GlcNAc(b1-4)GlcNAc"
    assert canonicalize_iupac("G2S2") == "Neu5Ac(a2-3/6)Gal(b1-4)GlcNAc(b1-2)Man(a1-3)[Neu5Ac(a2-3/6)Gal(b1-4)GlcNAc(b1-2)Man(a1-6)]Man(b1-4)GlcNAc(b1-4)GlcNAc"
    assert canonicalize_iupac("G1FN") == "Gal(b1-3/4)GlcNAc(b1-2)Man(a1-3/6)[GlcNAc(b1-2)Man(a1-3/6)][GlcNAc(b1-4)]Man(b1-4)GlcNAc(b1-4)[Fuc(a1-6)]GlcNAc"
    assert canonicalize_iupac("G0F-N") == canonicalize_iupac("FA1") == "GlcNAc(b1-2)Man(a1-3/6)[Man(a1-3/6)]Man(b1-4)GlcNAc(b1-4)[Fuc(a1-6)]GlcNAc"  # minus one GlcNAc, not bisected like G0FN
    assert canonicalize_iupac("G1-N") == canonicalize_iupac("A1G1")
    assert canonicalize_iupac("G0N") == "GlcNAc(b1-2)Man(a1-3)[GlcNAc(b1-2)Man(a1-6)][GlcNAc(b1-4)]Man(b1-4)GlcNAc(b1-4)GlcNAc"
    assert canonicalize_iupac("G2FNS2") == "Neu5Ac(a2-3/6)Gal(b1-4)GlcNAc(b1-2)Man(a1-3)[Neu5Ac(a2-3/6)Gal(b1-4)GlcNAc(b1-2)Man(a1-6)][GlcNAc(b1-4)]Man(b1-4)GlcNAc(b1-4)[Fuc(a1-6)]GlcNAc"
    for name in ["G1S", "G1FS", "G1NS", "G1FNS", "G2S", "G2FS", "G2NS", "G2FNS"]:  # IgG names with the sialic acid count; G2S1, G1NS1 were read as Oxford names without antennary GlcNAc
        assert canonicalize_iupac(name + "1") == canonicalize_iupac(name)
    for name in ("GM2", "GD1b", "SM4", "high mannose"):  # common names give canonical sequences, so a second pass changes nothing
        assert canonicalize_iupac(canonicalize_iupac(name)) == canonicalize_iupac(name)
    assert canonicalize_iupac("G1FS") == "Neu5Ac(a2-3/6)Gal(b1-3/4)GlcNAc(b1-2)Man(a1-3/6)[GlcNAc(b1-2)Man(a1-3/6)]Man(b1-4)GlcNAc(b1-4)[Fuc(a1-6)]GlcNAc"
    assert canonicalize_iupac("redEnd--??1D-GalNAc,p--??2D-KDN,p$MONO,Und,-H,0,redEnd") == "Kdn(a2-?)GalNAc"
    assert canonicalize_iupac("2AB--?b1D-GlcNAc,p--4b1D-GlcNAc,p--4b1D-Man,p(--3a1D-Man,p)--6a1D-Man,p$MONO,Und,0,2AB") == "Man(a1-3)[Man(a1-6)]Man(b1-4)GlcNAc(b1-4)GlcNAc"  # a labelled reducing end
    assert canonicalize_iupac("redEnd--??1D-Glc,p--4b1D-Gal,p(--3a2D-NeuGc,p@270)--4b1D-GalNAc,p$MONO,Und,-H,0,redEnd") == "Neu5Gc(a2-3)[GalNAc(b1-4)]Gal(b1-4)Glc"
    assert canonicalize_iupac("redEnd--??1D-GalNAc,p(--3b1D-Gal,p(--3a2D-NeuAc,p)--6?1S)--6b1D-GlcNAc,p--4b1D-Gal,p$MONO,Und,-2H,0,redEnd") == "Neu5Ac(a2-3)Gal6S(b1-3)[Gal(b1-4)GlcNAc(b1-6)]GalNAc"
    assert canonicalize_iupac("redEnd--?b1D-GlcNAc,p--4b1D-GlcNAc,p--4b1D-Man,p((--3a1D-Man,p--2b1D-GlcNAc,p)--4b1D-GlcNAc,p)--6a1D-Man,p--2b1D-GlcNAc,p$MONO,Und,-H,0,redEnd") == "GlcNAc(b1-2)Man(a1-3)[GlcNAc(b1-2)Man(a1-6)][GlcNAc(b1-4)]Man(b1-4)GlcNAc(b1-4)GlcNAc"
    assert canonicalize_iupac("redEnd--?b1D-GlcNAc,p--4b1D-GlcNAc,p--4b1D-Man,p((--3a1D-Man,p--??1D-GlcNAc,p)--4b1D-GlcNAc,p)--6a1D-Man,p--??1D-GlcNAc,p}--??1D-GlcNAc,p$MONO,Und,-H,0,redEnd") == "{GlcNAc(?1-?)}GlcNAc(?1-?)Man(a1-3)[GlcNAc(?1-?)Man(a1-6)][GlcNAc(b1-4)]Man(b1-4)GlcNAc(b1-4)GlcNAc"
    assert canonicalize_iupac("redEnd--?a1D-GalNAc,p(--6b1D-GlcNAc,p)--3b1D-Gal,p--??1D-GlcNAc,p(--??1L-Fuc,p)--??1S$MONO,Und,-H,0,redEnd") == "Fuc(a1-?)GlcNAcOS(?1-?)Gal(b1-3)[GlcNAc(b1-6)]GalNAc"
    assert canonicalize_iupac("freeEnd--?b1D-GlcNAc,p(--6a1L-Fuc,p)--4b1D-GlcNAc,p--4b1D-Man,p(--3a1D-Man,p(--??1D-GlcNAc,p--??1D-Gal,p--??2D-NeuAc,p)--??1D-GlcNAc,p--??1D-Gal,p--??2D-NeuAc,p--8a2D-NeuAc,p)--6a1D-Man,p(--??1D-Man,p)--??1D-Man,p$MONO,Und,-2H,0,freeEnd") == "Neu5Ac(a2-8)Neu5Ac(a2-3/6)Gal(?1-?)GlcNAc(?1-?)[Neu5Ac(a2-3/6)Gal(?1-?)GlcNAc(?1-?)]Man(a1-3)[Man(?1-?)[Man(?1-?)]Man(a1-6)]Man(b1-4)GlcNAc(b1-4)[Fuc(a1-6)]GlcNAc"
    assert canonicalize_iupac('freeEnd--?b1D-GlcNAc,p--4b1D-GlcNAc,p--4b1D-Man,p((--3a1D-Man,p--2b1D-GlcNAc,p@270--4b1D-Gal,p--3a2D-NeuAc,p@315)--4b1D-GlcNAc,p)--6a1D-Man,p--2b1D-GlcNAc,p@270--4b1D-Gal,p--3a2D-NeuAc,p@315$MONO,Und,-2H,0,freeEnd')  == 'Neu5Ac(a2-3)Gal(b1-4)GlcNAc(b1-2)Man(a1-3)[Neu5Ac(a2-3)Gal(b1-4)GlcNAc(b1-2)Man(a1-6)][GlcNAc(b1-4)]Man(b1-4)GlcNAc(b1-4)GlcNAc'
    assert canonicalize_iupac("freeEnd--?D-GalNAc--3b1D-GlcNAc,p(--3a1D-Gal,p)--4a1D-Fuc,p$MONO,perMe,Na,0,freeEnd") == "Gal(a1-3)[D-Fuc(a1-4)]GlcNAc(b1-3)GalNAc"
    assert canonicalize_iupac("freeEnd--??1D-Qui(--2b1D-Glc,p)--4b1D-Qui,p") == "Glc(b1-2)[Qui(b1-4)]Qui"
    assert canonicalize_iupac("freeEnd--?[--4b1L-Rha,p--3a1D-Glc,p((--3a1L-Rha,p)--4b1D-Glc,p--?])--6b1D-Glc,p") == "Rha(a1-3)[Glc(b1-4)][Glc(b1-6)]Glc(a1-3)Rha"
    assert canonicalize_iupac("freeEnd--?b1D-GlcNAc,p(--4b1D-GlcNAc,p--4b1D-Man,p(--3a1D-Man,p--2b1D-GlcNAc,p--4b1D-GalNAc,p--??1S)--6a1D-Man,p(--3a1D-Man,p)--6a1D-Man,p)--6a1L-Fuc,p$MONO,perMe,Na,0,freeEnd") == "GalNAcOS(b1-4)GlcNAc(b1-2)Man(a1-3)[Man(a1-3)[Man(a1-6)]Man(a1-6)]Man(b1-4)GlcNAc(b1-4)[Fuc(a1-6)]GlcNAc"
    assert canonicalize_iupac("freeEnd--??1L-Ara--5[--5a1L-Ara,f--?]--5a1L-Ara,f$MONO,perMe,Na,0,freeEnd") == "Araf(a1-5)Araf(a1-5)Araf(a1-5)Araf(a1-5)Araf(a1-5)Araf(a1-5)Ara"
    assert canonicalize_iupac("freeEnd--??1D-GlcNAc,o(--4b1D-GlcNAc,p--4b1D-Man,p(--3a1D-Man,p(--2b1D-GlcNAc,p--4b1D-Gal,p)--4b1D-GlcNAc,p(--3a1L-Fuc,p)--4b1D-Gal,p)--6a1D-Man,p--2b1D-GlcNAc,p(--3a1L-Fuc,p)--4b1D-Gal,p)--6a1L-Fuc,p$MONO,perMe,Na,0,freeEnd") == "Gal(b1-4)GlcNAc(b1-2)[Fuc(a1-3)[Gal(b1-4)]GlcNAc(b1-4)]Man(a1-3)[Fuc(a1-3)[Gal(b1-4)]GlcNAc(b1-2)Man(a1-6)]Man(b1-4)GlcNAc(b1-4)[Fuc(a1-6)]GlcNAc-ol"
    assert canonicalize_iupac("freeEnd--?D-GlcNAc,p(--3a1L-Fuc,p)--4b1D-GlcNAc,p--4b1D-Man,p((--2b1D-Xyl,p)--3a1D-Man,p--2b1D-GlcNAc,p)--6a1D-Man,p--2b1D-GlcNAc,p$MONO,perMe,Na,0,freeEnd") == "GlcNAc(b1-2)Man(a1-3)[GlcNAc(b1-2)Man(a1-6)][Xyl(b1-2)]Man(b1-4)GlcNAc(b1-4)[Fuc(a1-3)]GlcNAc"
    assert canonicalize_iupac("freeEnd--?D-Ara,f--2?1D-Ara,f--5?1D-Man,p--2?1D-Man,p--2?1D-Man,p$MONO,perMe,Na,0,freeEnd") == "Man(?1-2)Man(?1-2)Man(?1-5)D-Araf(?1-2)D-Araf"
    assert canonicalize_iupac("EtOH=28.0000u--?b1D-Glc,p--4b1D-Gal,p(--4b1D-GalNAc,p--3b1D-Gal,p)--3a2D-NeuAc,p}--?a2D-NeuAc,p$MONO,Und,-H,0,EtOH=28.0000u") == "{Neu5Ac(a2-3/6)}Gal(b1-3)GalNAc(b1-4)[Neu5Ac(a2-3)]Gal(b1-4)Glc"
    assert canonicalize_iupac("WURCS=2.0/5,7,6/[u2122h_2*NCC/3=O][a2122h-1b_1-5_2*NCC/3=O][a1122h-1b_1-5][a1122h-1a_1-5][a2112h-1b_1-5_2*NCC/3=O_4*OSO/3=O/3=O]/1-2-3-4-2-5-4/a4-b1_b4-c1_c3-d1_c6-g1_d2-e1_e4-f1") == "GalNAc4S(b1-4)GlcNAc(b1-2)Man(a1-3)[Man(a1-6)]Man(b1-4)GlcNAc(b1-4)GlcNAc"
    assert canonicalize_iupac("WURCS=2.0/8,15,14/[u2122h_2*NCC/3=O][a2122h-1b_1-5_2*NCC/3=O][a1122h-1b_1-5][a1122h-1a_1-5][a1221m-1a_1-5][a2112h-1b_1-5][Aad21122h-2a_2-6_5*NCCO/3=O][Aad21122h-2a_2-6_5*NCC/3=O]/1-2-3-4-2-5-6-7-8-4-2-5-6-8-5/a4-b1_a6-o1_b4-c1_c3-d1_c6-j1_d2-e1_e3-f1_e4-g1_h8-i2_j2-k1_k3-l1_k4-m1_h2-g3|g6_n2-m3|m6 ") == "Neu5Ac(a2-8)Neu5Gc(a2-3/6)Gal(b1-4)[Fuc(a1-3)]GlcNAc(b1-2)Man(a1-3)[Neu5Ac(a2-3/6)Gal(b1-4)[Fuc(a1-3)]GlcNAc(b1-2)Man(a1-6)]Man(b1-4)GlcNAc(b1-4)[Fuc(a1-6)]GlcNAc"
    assert canonicalize_iupac("WURCS=2.0/3,5,4/[a2122h-1b_1-5_2*NCC/3=O][a1122h-1b_1-5][a1122h-1a_1-5]/1-1-2-3-3/a4-b1_b4-c1_c3-d1_c6-e1") == "Man(a1-3)[Man(a1-6)]Man(b1-4)GlcNAc(b1-4)GlcNAc"
    assert canonicalize_iupac("WURCS=2.0/3,5,4/[a2122h-1b_1-5_2*NCC/3=O][a1221m-1b_1-5][a1122h-1a_1-5]/1-1-2-3-3/a4-b1_b4-c1_c3-d1_c6-e1") == "Man(a1-3)[Man(a1-6)]Fuc(b1-4)GlcNAc(b1-4)GlcNAc"
    assert canonicalize_iupac("WURCS=2.0/5,19,18/[a2122h-1x_1-5_2*NCC/3=O][a1122h-1x_1-5][a2112h-1x_1-5][Aad21122h-2x_2-6_5*NCC/3=O][a1221m-1x_1-5]/1-1-2-2-1-3-4-1-3-4-2-1-3-4-1-3-4-5-4/a?-b1_a?-r1_b?-c1_c?-d1_c?-k1_d?-e1_d?-h1_e?-f1_f?-g2_h?-i1_i?-j2_k?-l1_k?-o1_l?-m1_m?-n2_o?-p1_p?-q2_s2-a?|b?|c?|d?|e?|f?|g?|h?|i?|j?|k?|l?|m?|n?|o?|p?|q?|r?}") == "{Neu5Ac(a2-3/6)}Neu5Ac(a2-3/6)Gal(?1-?)GlcNAc(?1-?)[Neu5Ac(a2-3/6)Gal(?1-?)GlcNAc(?1-?)]Man(?1-?)[Neu5Ac(a2-3/6)Gal(?1-?)GlcNAc(?1-?)[Neu5Ac(a2-3/6)Gal(?1-?)GlcNAc(?1-?)]Man(?1-?)]Man(?1-?)GlcNAc(?1-?)[Fuc(a1-?)]GlcNAc"
    assert canonicalize_iupac("WURCS=2.0/4,8,7/[u2122h_2*NCC/3=O][a2121A-1a_1-5][a2122h-1a_1-5_2*NCC/3=O][a2122A-1b_1-5]/1-2-3-4-3-2-3-4/a4-b1_b4-c1_c4-d1_d4-e1_e4-f1_f4-g1_g4-h1") == "GlcA(b1-4)GlcNAc(a1-4)IdoA(a1-4)GlcNAc(a1-4)GlcA(b1-4)GlcNAc(a1-4)IdoA(a1-4)GlcNAc"
    assert canonicalize_iupac("WURCS=2.0/6,9,8/[a2122h-1a_1-5_2*NCC/3=O][a1221m-1a_1-5][a2122h-1b_1-5_2*NCC/3=O][a1122h-1b_1-5][a212h-1b_1-5][a1122h-1a_1-5]/1-2-3-4-5-6-3-6-3/a3-b1_a4-c1_c4-d1_d2-e1_d3-f1_d6-h1_f2-g1_h2-i1") == "GlcNAc(b1-2)Man(a1-3)[GlcNAc(b1-2)Man(a1-6)][Xyl(b1-2)]Man(b1-4)GlcNAc(b1-4)[Fuc(a1-3)]GlcNAc"
    assert canonicalize_iupac("WURCS=2.0/7,19,18/[u2122h_2*NCC/3=O][a2122h-1b_1-5_2*NCC/3=O][a1122h-1b_1-5][a1122h-1a_1-5][a1221m-1a_1-5][a2112h-1b_1-5][Aad21122h-2a_2-6_5*NCCO/3=O]/1-2-3-4-2-5-6-7-2-6-2-4-2-5-6-2-5-6-7/a4-b1_b4-c1_c3-d1_c4-k1_c6-l1_d2-e1_d4-i1_e3-f1_e4-g1_i4-j1_l2-m1_l6-p1_m3-n1_m4-o1_p3-q1_p4-r1_h2-g3|g6_s2-r3|r6 ") == "Neu5Gc(a2-3/6)Gal(b1-4)[Fuc(a1-3)]GlcNAc(b1-2)[Gal(b1-4)GlcNAc(b1-4)]Man(a1-3)[Neu5Gc(a2-3/6)Gal(b1-4)[Fuc(a1-3)]GlcNAc(b1-6)[Fuc(a1-3)[Gal(b1-4)]GlcNAc(b1-2)]Man(a1-6)][GlcNAc(b1-4)]Man(b1-4)GlcNAc(b1-4)GlcNAc"
    assert canonicalize_iupac("WURCS=2.0/2,2,1/[a1122h-1x_1-5][a2122h-1a_1-5_2*NCC/3=O]/1-2/a6-b1*OPO*/3O/3=O") == "GlcNAc1P(a1-6)Man"
    assert canonicalize_iupac("WURCS=2.0/1,2,1/[a2122h-1b_1-5]/1-1/a4-b1*OSO*/3=O/3=O") == "Glc1S(b1-4)Glc"
    assert canonicalize_iupac("WURCS=2.0/2,2,1/[u2112h][h222h]/1-2/a?-b?*OPO*/3O/3=O") == "GalOP(?1-?)Rib-ol"  # G67946JE
    assert canonicalize_iupac("WURCS=2.0/4,8,7/[a1211h-1b_1-5_2*NCC/3=O][a1122h-1b_1-5][a2211h-1a_1-5][a1122h-1a_1-5]/1-2-3-3-3-3-4-4/a4-b1_b3-c1_b6-e1_c2-d1_e3-f1_e6-g1_g2-h1") == "Man(a1-2)Man(a1-6)[L-Man(a1-3)]L-Man(a1-6)[L-Man(a1-2)L-Man(a1-3)]Man(b1-4)L-GlcNAc"
    assert canonicalize_iupac("WURCS=2.0/6,13,12/[a2122h-1x_1-5_2*NCC/3=O][a1221m-1a_1-5][a2122h-1b_1-5_2*NCC/3=O][a1122h-1b_1-5][a212h-1b_1-5][a1122h-1a_1-5]/1-2-3-4-5-6-6-6-6-6-6-6-6/a3-b1_a4-c1_c4-d1_d2-e1_d3-f1_d6-j1_f3-g1_f6-h1_h2-i1_j3-k1_j6-l1_l2-m1") == "Man(a1-2)Man(a1-6)[Man(a1-3)]Man(a1-3)[Man(a1-2)Man(a1-6)[Man(a1-3)]Man(a1-6)][Xyl(b1-2)]Man(b1-4)GlcNAc(b1-4)[Fuc(a1-3)]GlcNAc"
    assert canonicalize_iupac("WURCS=2.0/3,6,10/[u2122h_2*NSO/3=O/3=O][u21FFA][u2121A]/1-1-1-2-3-3/a?|b?|c?|d?|e?|f?}*OSO/3=O/3=O_a?|b?|c?|d?|e?|f?}*OSO/3=O/3=O_a?|b?|c?|d?|e?|f?}*OSO/3=O/3=O_a?|b?|c?|d?|e?|f?}*OSO/3=O/3=O_a?|b?|c?|d?|e?|f?}*OSO/3=O/3=O_a?|b?|c?|d?|e?|f?}-{a?|b?|c?|d?|e?|f?_a?|b?|c?|d?|e?|f?}-{a?|b?|c?|d?|e?|f?_a?|b?|c?|d?|e?|f?}-{a?|b?|c?|d?|e?|f?_a?|b?|c?|d?|e?|f?}-{a?|b?|c?|d?|e?|f?_a?|b?|c?|d?|e?|f?}-{a?|b?|c?|d?|e?|f?") == "{GlcNS(?1-?)}{GlcNS(?1-?)}{HexA(?1-?)}{IdoA(?1-?)}{IdoA(?1-?)}{OS}{OS}{OS}{OS}{OS}GlcNS"
    assert canonicalize_iupac("G07426YY") == "Gal(b1-4)GlcNAc(b1-2)Man(a1-3)[Gal(b1-4)GlcNAc(b1-2)Man(a1-6)]Man(b1-4)GlcNAc(b1-4)[Fuc(a1-6)]GlcNAc"
    assert canonicalize_iupac("G96417BZ") == "Man(a1-2)Man(a1-3)[Man(a1-3)[Man(a1-6)]Man(a1-6)]Man(b1-4)GlcNAc(b1-4)GlcNAc"
    assert canonicalize_iupac("G26039ES") == "Gal(b1-4)Glc-ol"
    assert canonicalize_iupac("G02923VP") == "GlcNAc(b1-2)Man(a1-3)[Man(a1-6)]Man(b1-4)GlcNAc(b1-4)[Fuc(a1-6)]GlcNAc"
    assert canonicalize_iupac("G59643LR") == "{Fuc(a1-?)[Gal(b1-?)]GlcNAc(?1-?)}{Neu5Ac(a2-3)Gal(b1-?)GlcNAc(?1-?)}Fuc(a1-?)[Gal(b1-?)]GlcNAc(b1-3)Gal(b1-?)GlcNAc(b1-3)Gal(b1-?)GlcNAc(b1-3)Gal(b1-4)Glc-ol"
    assert canonicalize_iupac("G03833LE") == "Man(a1-3)[Man(a1-6)]Man(b1-4)GlcNAc(b1-4)GlcNAc"  # a glycosidic topology takes the linkages every N-glycan core has
    assert canonicalize_iupac("G00381YD") == "{Man(a1-?)}{Man(a1-?)}{Man(a1-?)}Man(a1-3)[Man(a1-6)]Man(b1-4)GlcNAc(b1-4)GlcNAc-ol"
    assert canonicalize_iupac("G48814DZ") == "Fruf(b2-1)Gal"  # archived, replaced by G31454ZO
    assert canonicalize_iupac("G00088CJ") == "G00088CJ"  # compositions stay unresolved
    assert canonicalize_iupac("WURCS=2.0/5,5,4/[Aad1122h-2x_2-?][a11221h-1a_1-5][a11221h-1a_1-5_7*OP^XOCCN/3O/3=O][a2122h-1a_1-5_2*NCC/3=O][a2122h-1b_1-5]/1-2-3-4-5/a5-b1_b3-c1_b4-e1_c2-d1") == "GlcNAc(a1-2)LDManHep7PEtN(a1-3)[Glc(b1-4)]LDManHep(a1-5)Kdo"
    assert canonicalize_iupac("WURCS=2.0/6,11,10/[a2122h-1x_1-5_2*NCC/3=O][a2122h-1b_1-5_2*NCC/3=O][a1122h-1b_1-5][a1122h-1a_1-5][a2112h-1b_1-5][a1221m-1a_1-5]/1-2-3-4-2-5-4-2-6-2-5/a4-b1_a6-i1_b4-c1_c3-d1_c6-g1_d2-e1_e4-f1_g2-h1_j4-k1_j1-d4|d6|g4|g6}") == "{Gal(b1-4)GlcNAc(b1-?)}Gal(b1-4)GlcNAc(b1-2)Man(a1-3)[GlcNAc(b1-2)Man(a1-6)]Man(b1-4)GlcNAc(b1-4)[Fuc(a1-6)]GlcNAc"  # attachment alternatives across residues leave the part floating
    assert canonicalize_iupac("Man2F6P") == "Man2F6P"  # not Oxford
    assert canonicalize_iupac("Neu5Ac(a2-?)Neu5Gc(a2-?)Gal") == "Neu5Ac(a2-8)Neu5Gc(a2-3/6)Gal"
    assert canonicalize_iupac("Neu5Ac(a2-?)[Gal(b1-3)]Neu5Ac") == "Gal(b1-3)[Neu5Ac(a2-8)]Neu5Ac"  # the Neu acceptor sits behind a branch
    assert canonicalize_iupac("Neu5Ac(a2-?)Gal(b1-3)[Neu5Gc(a2-?)]Neu5Ac(a2-3)Gal") == "Neu5Ac(a2-3/6)Gal(b1-3)[Neu5Gc(a2-8)]Neu5Ac(a2-3)Gal"  # or the branch ends at it
    with pytest.raises(ValueError, match = 'repeating units'):
        canonicalize_iupac("WURCS=2.0/3,3,3/[a2211m-1a_1-5][a2122h-1a_1-5][a1122h-1b_1-5_2*NCC/3=O]/1-2-3/a2-b1_b4-c1_a1-c?~n")
    assert canonicalize_iupac(782) == "Gal(?1-?)[GlcNAcOS(?1-?)]GalNAc"
    assert canonicalize_iupac(
        72) == "Fuc(a1-2)Gal(b1-3/4)GlcNAc(b1-3)[Fuc(a1-2)Gal(b1-3/4)GlcNAc(b1-6)]Gal(b1-3)[GlcNAc(b1-6)]GalNAc"
    assert canonicalize_iupac(["Galb4GlcNAc", 782]) == ["Gal(b1-4)GlcNAc", "Gal(?1-?)[GlcNAcOS(?1-?)]GalNAc"]
    assert canonicalize_iupac(("Galb4GlcNAc",)) == ["Gal(b1-4)GlcNAc"]
    assert canonicalize_iupac([]) == []
    assert canonicalize_iupac(np.array([782, 72])) == canonicalize_iupac([782, 72])
    assert canonicalize_iupac(
        pd.Series(["Galb4GlcNAc", "Neu9,5Ac(a2-3)Gal(b1-3)GalNAc"], index = ['x', 'y'], name = 'glycan')).equals(
        pd.Series(["Gal(b1-4)GlcNAc", "Neu5Ac9Ac(a2-3)Gal(b1-3)GalNAc"], index = ['x', 'y'], name = 'glycan'))
    assert canonicalize_iupac(pd.Series([782])).tolist() == ["Gal(?1-?)[GlcNAcOS(?1-?)]GalNAc"]
    assert canonicalize_iupac(pd.Index(["Galb4GlcNAc"])).equals(pd.Index(["Gal(b1-4)GlcNAc"]))
    with pytest.raises(ValueError, match = 'non-empty'):
        canonicalize_iupac(pd.Series(["Galb4GlcNAc", np.nan]))
    assert canonicalize_iupac(
        "RES\n1b:o-dglc-HEX-0:0|1:aldi\n2b:a-lgal-HEX-1:5|6:d\n3b:b-dgal-HEX-1:5\nLIN\n1:1o(3+1)2d\n2:1o(4+1)3d") == "Fuc(a1-3)[Gal(b1-4)]Glc-ol"
    assert canonicalize_iupac(
        "RES\n1b:o-dgal-HEX-0:0|1:aldi\n2s:n-acetyl\n3b:b-dgal-HEX-1:5\nLIN\n1:1d(2+1)2n\n2:1o(3+1)3d") == "Gal(b1-3)GalNAc-ol"
    assert canonicalize_iupac(
        "RES\n1b:b-dglc-HEX-1:5|6:d\n2s:n-acetyl\n3b:b-dgal-HEX-1:5\n4b:a-lgal-HEX-1:5|6:d\nLIN\n1:1d(2+1)2n\n2:1o(3+1)3d\n3:1o(4+1)4d") == "Gal(b1-3)[Fuc(a1-4)]QuiNAc"
    assert canonicalize_iupac("RES\n1b:a-dglc-HEX-1:5\n2b:a-dglc-HEX-1:5|6:d\nLIN\n1:1o(4+1)2d") == "Qui(a1-4)Glc"
    assert canonicalize_iupac("RES\n1b:x-lgal-HEX-1:5") == "L-Gal"
    assert canonicalize_iupac(
        "RES\n1b:x-dglc-HEX-1:x\n2s:n-acetyl\n3b:x-dman-HEX-1:5\n4b:x-dman-HEX-1:5\n5b:x-dman-HEX-1:5\n6b:x-dman-HEX-1:5\n7b:x-dman-HEX-1:5\n8b:x-dman-HEX-1:5\n9b:x-dman-HEX-1:5\n10b:x-dman-HEX-1:5\nLIN\n1:1d(2+1)2n\n2:1o(-1+1)3d\n3:3o(-1+1)4d\n4:4o(-1+1)5d\n5:5o(-1+1)6d\n6:4o(-1+1)7d\n7:3o(-1+1)8d\n8:8o(-1+1)9d\n9:8o(-1+1)10d") == "Man(?1-?)Man(?1-?)[Man(?1-?)]Man(?1-?)[Man(?1-?)[Man(?1-?)]Man(?1-?)]Man(?1-?)GlcNAc"
    assert canonicalize_iupac(
        "freeEnd--1?1D-GlcNAc,p--4b1D-GlcNAc,p--4b1D-Man,p((--3a1D-Man,p)--4b1D-GlcNAc,p)--6a1D-Man,p--??1D-GlcNAc,p$MONO,Und,0,0,freeEnd") == "GlcNAc(?1-?)Man(a1-6)[Man(a1-3)][GlcNAc(b1-4)]Man(b1-4)GlcNAc(b1-4)GlcNAc"
    assert canonicalize_iupac(
        "redEnd--?D-Glc,o(--3a1L-Fuc,p)--4b1D-Gal,p$MONO,Und,0,0,redEnd") == "Fuc(a1-3)[Gal(b1-4)]Glc-ol"
    assert canonicalize_iupac(
        "WURCS=2.0/2,2,1/[a2112h-1x_1-4_2*NCC/3=O][a2112h-1x_1-5_2*NCC/3=O]/1-2/a?-b1") == "GalNAc(?1-?)GalfNAc"
    assert canonicalize_iupac("Gala") == "Gal"
    assert canonicalize_iupac("RES\n1b:b-dara-HEX-2:5|2:keto\n2b:a-dglc-HEX-1:5\nLIN\n1:1o(2+1)2d") == "Fruf(b2-1)Glc"  # sucrose, as IUPAC writes it (2-Carb-36.2)
    assert canonicalize_iupac(
        "RES\n1b:x-dglc-HEX-1:5\n2s:n-acetyl\n3b:b-dgal-HEX-1:5\n4b:a-lxyl-HEX-1:5|4:d|6:d\nLIN\n1:1d(2+1)2n\n2:1o(4+1)3d\n3:3o(2+1)4d") == "4d6dHex(a1-2)Gal(b1-4)GlcNAc"
    assert canonicalize_iupac(
        "RES\n1b:b-dglc-HEX-1:5\n2s:n-acetyl\n3b:b-dgal-HEX-1:5\n4b:a-lxyl-HEX-1:5|3:d|6:d\n5b:a-lxyl-HEX-1:5|3:d|6:d\nLIN\n1:1d(2+1)2n\n2:1o(3+1)3d\n3:3o(2+1)4d\n4:1o(4+1)5d") == "Col(a1-2)Gal(b1-3)[Col(a1-4)]GlcNAc"
    assert canonicalize_iupac("RES\n1b:x-lxyl-PEN-1:5") == "L-Xyl"
    assert canonicalize_iupac(
        "RES\n1b:x-dglc-HEX-1:5\n2b:x-dgal-HEX-1:5\n3b:x-dgro-dgal-NON-2:6|1:a|2:keto|3:d\n4s:n-acetyl\n5s:amino\nLIN\n1:1o(-1+1)2d\n2:2o(-1+2)3d\n3:3d(5+1)4n\n4:3d(1+1)5n") == "Neu1N5Ac(a2-3/6)Gal(?1-?)Glc"  # positional order, as df_glycan writes Neu1N5Ac
    assert canonicalize_iupac(
        "WURCS=2.0/2,2,1/[a2122h-1b_1-5_2*NCC/3=O][a5122h-1b_1-5_2*NCC/3=O]/1-2/a4-b2") == "ManNAc(b2-4)GlcNAc"
    assert canonicalize_iupac(
        "WURCS=2.0/3,3,2/[a2122h-1x_1-5_2*NCC/3=O][a2112h-1b_1-5][a12d1m-1a_1-5]/1-2-3/a4-b1_b2-c1") == "4dFuc(a1-2)Gal(b1-4)GlcNAc"  # read off smiles.py's 4dFuc, configuration and all
    assert canonicalize_iupac("Gal(b1-4)[Hex6S(?1-?)]HexNAc") == "Gal(b1-4)[Hex6S(?1-?)]HexNAc"
    assert canonicalize_iupac("Gal(b1-4)GlcNSOS") == "Gal(b1-4)GlcNSOS"
    assert canonicalize_iupac("freeEnd--1?1D-GlcNAc,p(--4b1D-GlcNAc,p--4b1D-Man,p(--3a1D-Man,p(--2b1D-GlcNAc,p--4b1D-Gal,p--3a2D-NeuAc,p)--4b1D-GlcNAc,p--4b1D-Gal,p--3S)--6a1D-Man,p(--2b1D-GlcNAc,p--4b1D-Gal,p--3a2D-NeuAc,p)--6b1D-GlcNAc,p--4b1D-Gal,p--3a2D-NeuAc,p)--6a1L-Fuc,p$MONO,Und,0,0,freeEnd") == "Neu5Ac(a2-3)Gal(b1-4)GlcNAc(b1-2)[Gal3S(b1-4)GlcNAc(b1-4)]Man(a1-3)[Neu5Ac(a2-3)Gal(b1-4)GlcNAc(b1-2)[Neu5Ac(a2-3)Gal(b1-4)GlcNAc(b1-6)]Man(a1-6)]Man(b1-4)GlcNAc(b1-4)[Fuc(a1-6)]GlcNAc"
    assert canonicalize_iupac("WURCS=2.0/3,10,9/[a2122h-1b_1-5_2*NCC/3=O][a1122h-1b_1-5][a1122h-1a_1-5]/1-1-2-3-1-1-3-1-1-1/a4-b1_b4-c1_c3-d1_c4-f1_c6-g1_d2-e1_g2-h1_g4-i1_g6-j1") == "GlcNAc(b1-2)Man(a1-3)[GlcNAc(b1-2)[GlcNAc(b1-4)][GlcNAc(b1-6)]Man(a1-6)][GlcNAc(b1-4)]Man(b1-4)GlcNAc(b1-4)GlcNAc"
    assert canonicalize_iupac("NeuAca2-3Galb1-4GlcNAcb1-2((3S)Galb1-4GlcNAcb1-4)Mana1-3(NeuAca2-3Galb1-4GlcNAcb1-2(NeuAca2-3Galb1-4GlcNAcb1-6)Mana1-6)Manb1-4GlcNAcb1-4(Fuca1-6)GlcNAc") == "Neu5Ac(a2-3)Gal(b1-4)GlcNAc(b1-2)[Gal3S(b1-4)GlcNAc(b1-4)]Man(a1-3)[Neu5Ac(a2-3)Gal(b1-4)GlcNAc(b1-2)[Neu5Ac(a2-3)Gal(b1-4)GlcNAc(b1-6)]Man(a1-6)]Man(b1-4)GlcNAc(b1-4)[Fuc(a1-6)]GlcNAc"
    assert canonicalize_iupac("WURCS=2.0/5,13,12/[a2122h-1b_1-5_2*NCC/3=O][a1122h-1b_1-5][a1122h-1a_1-5][a2112h-1b_1-5][a2112h-1a_1-5]/1-1-2-3-1-1-1-3-1-1-1-4-5/a4-b1_b4-c1_c3-d1_c4-g1_c6-h1_d2-e1_d4-f1_h2-i1_h4-j1_h6-k1_l3-m1_l1-a4|b4|c4|d4|e4|f4|g4|h4|i4|j4|k4}") == "{Gal(a1-3)Gal(b1-4)}GlcNAc(b1-2)[GlcNAc(b1-4)]Man(a1-3)[GlcNAc(b1-2)[GlcNAc(b1-4)][GlcNAc(b1-6)]Man(a1-6)][GlcNAc(b1-4)]Man(b1-4)GlcNAc(b1-4)GlcNAc"
    assert canonicalize_iupac("RES 1b:a-lgal-HEX-1:5|6:d") == "Fuc"
    assert canonicalize_iupac("""RES
1b:x-HEX-x:x
2b:x-HEX-x:x
3b:x-HEX-x:x
4b:x-HEX-x:x
5b:x-HEX-x:x
6b:x-HEX-x:x
7b:x-HEX-x:x|6:d""") == "{6dHex(?1-?)}{Hex(?1-?)}{Hex(?1-?)}{Hex(?1-?)}{Hex(?1-?)}{Hex(?1-?)}Hex"
    assert canonicalize_iupac("""RES
1b:b-dglc-HEX-1:5
2s:n-acetyl
3b:b-dglc-HEX-1:5
4s:n-acetyl
5b:b-dman-HEX-1:5
6b:a-dman-HEX-1:5
7b:a-dman-HEX-1:5
LIN
1:1d(2+1)2n
2:1o(4+1)3d
3:3d(2+1)4n
4:3o(4+1)5d
5:5o(3+1)6d
6:5o(6+1)7d""") == "Man(a1-3)[Man(a1-6)]Man(b1-4)GlcNAc(b1-4)GlcNAc"
    assert canonicalize_iupac("""RES
1b:b-dglc-HEX-1:5
2s:n-acetyl
3b:b-dglc-HEX-1:5
4s:n-acetyl
5b:b-dman-HEX-1:5
6b:a-dman-HEX-1:5
7b:b-dglc-HEX-1:5
8s:n-acetyl
9b:b-dgal-HEX-1:5
10b:b-dglc-HEX-1:5
11s:n-acetyl
12b:b-dgal-HEX-1:5
13b:a-dman-HEX-1:5
14b:b-dglc-HEX-1:5
15s:n-acetyl
16b:b-dgal-HEX-1:5
17b:b-dglc-HEX-1:5
18s:n-acetyl
19b:b-dgal-HEX-1:5
20b:b-dglc-HEX-1:5
21s:n-acetyl
22b:b-dgal-HEX-1:5
23b:b-dglc-HEX-1:5
24s:n-acetyl
25b:b-dgal-HEX-1:5
26b:a-lgal-HEX-1:5|6:d
LIN
1:1d(2+1)2n
2:1o(4+1)3d
3:3d(2+1)4n
4:3o(4+1)5d
5:5o(3+1)6d
6:6o(2+1)7d
7:7d(2+1)8n
8:7o(4+1)9d
9:6o(4+1)10d
10:10d(2+1)11n
11:10o(4+1)12d
12:5o(6+1)13d
13:13o(2+1)14d
14:14d(2+1)15n
15:14o(4+1)16d
16:16o(3+1)17d
17:17d(2+1)18n
18:17o(4+1)19d
19:13o(6+1)20d
20:20d(2+1)21n
21:20o(4+1)22d
22:22o(3+1)23d
23:23d(2+1)24n
24:23o(4+1)25d
25:1o(6+1)26d""") == "Gal(b1-4)GlcNAc(b1-3)Gal(b1-4)GlcNAc(b1-2)[Gal(b1-4)GlcNAc(b1-3)Gal(b1-4)GlcNAc(b1-6)]Man(a1-6)[Gal(b1-4)GlcNAc(b1-2)[Gal(b1-4)GlcNAc(b1-4)]Man(a1-3)]Man(b1-4)GlcNAc(b1-4)[Fuc(a1-6)]GlcNAc"
    assert canonicalize_iupac("""RES
1b:b-dglc-HEX-1:5
2s:n-acetyl
3b:b-dglc-HEX-1:5
4s:n-acetyl
5b:b-dman-HEX-1:5
6b:a-dman-HEX-1:5
7b:b-dglc-HEX-1:5
8s:n-acetyl
9b:b-dgal-HEX-1:5
10b:a-dman-HEX-1:5
11b:b-dglc-HEX-1:5
12s:n-acetyl
13b:b-dgal-HEX-1:5
14b:b-dglc-HEX-1:5
15s:n-acetyl
16b:b-dgal-HEX-1:5
17b:a-lgal-HEX-1:5|6:d
LIN
1:1d(2+1)2n
2:1o(4+1)3d
3:3d(2+1)4n
4:3o(4+1)5d
5:5o(-1+1)6d
6:6o(2+1)7d
7:7d(2+1)8n
8:7o(4+1)9d
9:5o(-1+1)10d
10:10o(-1+1)11d
11:11d(2+1)12n
12:11o(4+1)13d
13:10o(2+1)14d
14:14d(2+1)15n
15:14o(4+1)16d
16:1o(6+1)17d
UND
UND1:100.0:100.0
ParentIDs:1|3|5|6|7|9|10|11|13|14|16|17
SubtreeLinkageID1:o(3+2)d
RES
18b:a-dgro-dgal-NON-2:6|1:a|2:keto|3:d
19s:n-acetyl
LIN
17:18d(5+1)19n
UND2:100.0:100.0
ParentIDs:1|3|5|6|7|9|10|11|13|14|16|17
SubtreeLinkageID1:o(3+2)d
RES
20b:a-dgro-dgal-NON-2:6|1:a|2:keto|3:d
21s:n-acetyl
LIN
18:20d(5+1)21n
UND3:100.0:100.0
ParentIDs:1|3|5|6|7|9|10|11|13|14|16|17
SubtreeLinkageID1:o(6+2)d
RES
22b:a-dgro-dgal-NON-2:6|1:a|2:keto|3:d
23s:n-acetyl
LIN
19:22d(5+1)23n""") == "{Neu5Ac(a2-3)}{Neu5Ac(a2-3)}{Neu5Ac(a2-6)}Gal(b1-4)GlcNAc(b1-2)Man(a1-?)[Gal(b1-4)GlcNAc(b1-2)[Gal(b1-4)GlcNAc(b1-?)]Man(a1-?)]Man(b1-4)GlcNAc(b1-4)[Fuc(a1-6)]GlcNAc"
    assert canonicalize_iupac("""RES
1b:a-dgal-HEX-1:5
2s:n-acetyl
3b:b-dgal-HEX-1:5
4b:b-dglc-HEX-1:5
5s:n-acetyl
6s:sulfate
LIN
1:1d(2+1)2n
2:1o(3+1)3d
3:1o(6+1)4d
4:4d(2+1)5n
5:4o(6+1)6n""") == "Gal(b1-3)[GlcNAc6S(b1-6)]GalNAc"
    assert canonicalize_iupac("""RES
1b:b-dglc-HEX-1:5
2s:n-acetyl
3b:b-dgal-HEX-1:5
4b:a-lxyl-HEX-1:5|3:d|6:d
5b:a-lxyl-HEX-1:5|3:d|6:d
LIN
1:1d(2+1)2n
2:1o(3+1)3d
3:3o(2+1)4d
4:1o(4+1)5d""") == "Col(a1-2)Gal(b1-3)[Col(a1-4)]GlcNAc"
    assert canonicalize_iupac("""ENTRY     XYZ          Glycan
NODE      5
          1     GlcNAc     15.0     7.0
          2     GlcNAc      8.0     7.0
          3     Man         1.0     7.0
          4     Man        -6.0    12.0
          5     Man        -6.0     2.0
EDGE      4
          1     2:b1       1:4
          2     3:b1       2:4
          3     5:a1       3:3
          4     4:a1       3:6
///""") == "Man(a1-3)[Man(a1-6)]Man(b1-4)GlcNAc(b1-4)GlcNAc"
    assert canonicalize_iupac("""ENTRY	
NODE        2
            1   GalNAc      0     0
            2   Gal       -10     0
EDGE        1
            1     2:a1    1:3""") == "Gal(a1-3)GalNAc"
    assert canonicalize_iupac("""ENTRY       Fuc_Bis_N        Glycan
NODE        7
            1     fuc     12.0     7.0
            2     glcnac     19.0     2.0
            3     glcnac     12.0     2.0
            4     man     5.0     2.0
            5     man     -2.0     7.0
            6     glcnac     -2.0     2.0
            7     man     -2.0     -3.0
EDGE        6
            1     1:a1     2:6
            2     3:b1     2:4
            3     4:b1     3:4
            4     5:a1     4:6
            5     6:b1     4:4
            6     7:a1     4:3
///""") == "Man(a1-3)[GlcNAc(b1-4)][Man(a1-6)]Man(b1-4)GlcNAc(b1-4)[Fuc(a1-6)]GlcNAc"
    assert canonicalize_iupac("""ENTRY       G00024        Glycan
NODE        3
            1   Ser     8     0
            2   GalNAc     -1     0
            3   Gal       -10     0
EDGE        2
            1     2:a1    1
            2     3:b1    2:3
///""") == "Gal(b1-3)GalNAc1Ser"
    assert canonicalize_iupac("""ENTRY       G00012        Glycan
NODE        8
            1   Asn        20    -2
            2   GlcNAc     11    -2
            3   GlcNAc      2    -2
            4   Man        -6    -2
            5   Man       -13     3
            6   Man       -13    -7
            7   Man       -20     8
            8   Man       -20    -2
EDGE        7
            1     2:b1    1
            2     3:b1    2:4
            3     4:b1    3:4
            4     5:a1    4:6
            5     6:a1    4:3
            6     7:a1    5:6
            7     8:a1    5:3
///""") == "Man(a1-3)[Man(a1-6)]Man(a1-6)[Man(a1-3)]Man(b1-4)GlcNAc(b1-4)GlcNAc1Asn"
    assert canonicalize_iupac("""ENTRY       G99999        Glycan
NODE        6
            1   GlcNAc      0     0
            2   Gal        -8     2
            3   LFuc       -8    -2
            4   GlcA      -16     2
            5   S         -16    -2
            6   Neu5Gc    -24     2
EDGE        5
            1     2:b1    1:4
            2     3:a1    1:3
            3     4:b1    2:3
            4     5       2:6
            5     6:a2    4:4
///""") == "Neu5Gc(a2-4)GlcA(b1-3)Gal6S(b1-4)[Fuc(a1-3)]GlcNAc"

    def kegg(nodes: list[str], edges: list[str]) -> str:
        "Builds a KCF entry as KEGG writes it from its node names and edges"
        node_lines = ''.join(f"            {i}   {n}   {-8 * i}   0\n" for i, n in enumerate(nodes, 1))
        edge_lines = ''.join(f"            {i}   {e}\n" for i, e in enumerate(edges, 1))
        return f"ENTRY       G00000        Glycan\nNODE        {len(nodes)}\n{node_lines}EDGE        {len(edges)}\n{edge_lines}///"

    for nodes, edges, glycan in [(["Fuc", "Glc"], ["2:b1 1:3"], "Glc(b1-3)D-Fuc"), (["AllNAc", "AllNAc"], ["2:b1 1:4"], "D-AllNAc(b1-4)D-AllNAc"), (["Gal", "LFuc"], ["2:a1 1:2"], "Fuc(a1-2)Gal"),  # G00351, G00926: a bare name is D
                                 (["Glc", "Fruf"], ["2:b2 1:a1"], "Fruf(b2-1)Glc"), (["Fruf", "Glc"], ["2:a1 1:b2"], "Glc(a1-2)Fruf"), (["Gal", "Glc"], ["2:1 1:4"], "Glc(?1-4)Gal"),  # both anomers of sucrose, an unknown anomer
                                 (["Ser/Thr", "GlcNAc", "Gal"], ["2:a1 1:3", "3:b1 2:4"], "Gal(b1-4)GlcNAc"), (["PP-Dol", "GlcNAc", "GlcNAc"], ["2:a1 1", "3:b1 2:4"], "GlcNAc(b1-4)GlcNAc"), (["Cer", "Gal6Aep"], ["2:b1 1:1"], "Gal1Cer6Aep"),  # G00238, G00002: carriers are no residues
                                 (["Ino(acyl)-P", "GlcN", "P", "Man", "EtN", "protein"], ["2:a1 1:6", "4:a1 2:4", "4:2 3", "5 3", "6 5"], "Man2PEtN(a1-4)GlcN(a1-6)Ins"),  # G00142: a GPI anchor, with the residue pointing at its phosphate
                                 (["GalNAc", "S", "L4-en-thrHexA"], ["2 1:4", "3:a1 1:3"], "L-4dThrHexA4en(a1-3)GalNAc4S"), (["Gal", "L3,6-Anhydro-Gal"], ["2:a1 1:3"], "3,6-Anhydro-L-Gal(a1-3)Gal"),  # G00353, G00684: KEGG's own spellings
                                 (["Qui", "2,6daraHex3NAc"], ["2:b1 1:3"], "Oli3NAc(b1-3)Qui"), (["Dig", "Cym"], ["2:b1 1:4"], "Dig3Me(b1-4)Dig"), (["Dig", "Dig3Formyl"], ["2:b1 1:4"], "Dig3Fo(b1-4)Dig"), (["Gal", "Neu5Gc4Ac"], ["2:a2 1:3"], "Neu4Ac5Gc(a2-3)Gal"),
                                 (["Hex", "dHex"], ["2:1 1"], "dHex(?1-?)Hex"), (["D/LGlc", "Glc"], ["2:a1 1:4"], "Glc(a1-4)Glc"), (["Gal3S", "fuc"], ["2:a1 1:2"], "Fuc(a1-2)Gal3S")]:
        assert canonicalize_iupac(kegg(nodes, edges)) == glycan
    # ...and glycan_to_kcf writes it, numbered from the reducing end as KEGG does, with substituents as their own nodes
    assert glycan_to_kcf("Gal(b1-3)GalNAc") == ("ENTRY       glycowork                   Glycan\nNODE        2\n            1   GalNAc       4     0\n            2   Gal         -4     0\n"
                                                "EDGE        1\n            1     2:b1    1:3\n///")
    assert glycan_to_kcf("Neu4Ac5Gc(a2-3)Gal6S(b1-4)[Fuc(a1-3)]GlcNAc1Asn", entry = "G1") == ("ENTRY       G1                          Glycan\nNODE        6\n            1   Asn            12    -2\n            2   GlcNAc          4    -2\n"
                                                                                               "            3   Gal            -4     4\n            4   S             -12     8\n            5   LFuc           -4    -8\n            6   Neu5Gc4Ac     -12     0\n"
                                                                                               "EDGE        5\n            1     2:1     1\n            2     3:b1    2:4\n            3     4       3:6\n            4     5:a1    2:3\n            5     6:a2    3:3\n///")
    for glycan in ["Man(a1-3)[Man(a1-6)]Man(b1-4)GlcNAc(b1-4)[Fuc(a1-6)]GlcNAc", "Neu5Ac(a2-3/6)Gal(b1-3/4)GlcNAc", "D-Fuc(b1-3)Gal", "IdoA2S(a1-4)GlcNS6S", "IdoA2S(a1-4)GlcN2S6S", "L-4dThrHexA4en2S(a1-3)GalNAc4S", "Dig3Me(b1-4)Dig", "Dig3Ac4Ac(b1-4)Dig3Ac",
                   "Dig3Fo4Fo(b1-4)Dig3Fo", "Oli3NAc(b1-3)Qui", "GlcNAc1P(a1-6)Man", "GlcNAc(b1-6)Man6P", "GlcNAc(?1-?)Man", "Rib5P-ol(5-1)Rib5P-ol", "Ribf(b1-1)Rib5P(5-3)Ribf", "Gal(b1-3)GalNAc-ol", "GalOS(b1-4)GlcNAc", "dHex(?1-?)Hex", "Glc", "Gal1Cer6Aep", "GlcN1P2Pam",
                   "3,6-Anhydro-L-Gal(a1-3)Gal", "Gal(a1-3)2,5-Anhydro-D-Alt-ol", "Glc(a1-4)[Gal(b1-6)]2,5-Anhydro-D-Tal", "QuiNAc(b1-4)D-2,7-Anhydro-3dManHep-ulosonic", "Gal(b1-4)Glc2S3S5S6S-onic", "Fruf(b2-1)Glc", "Man6PEtN(a1-2)Man(a1-6)Man2PEtN(a1-4)GlcN(a1-6)Ins",
                   "Ribf(b1-5)GalfNAc(b1-4)[DLGlcHep3Me6Me(a1-3)]GlcA6EtN(a1-2)Ribf", "Rha(a1-2)Ara(a1-4)Gal(a1-2)AcefA(b1-3)Rha(b1-5)Apif", "Glc(b1-3)Glc6Ac1Fer(a1-2)FrufOBz1Coum"]:
        assert canonicalize_iupac(glycan_to_kcf(glycan)) == canonicalize_iupac(glycan)
    for glycan in ["{Fuc(a1-?)}Gal(b1-4)GlcNAc", "[Gal(b1-4)GlcNAc(b1-3)]Gal"]:
        with pytest.raises(ValueError, match = "KCF"):
            glycan_to_kcf(glycan)
    with pytest.raises(ValueError, match = "not a linkage KCF can write"):  # a phosphodiester between two residues
        glycan_to_kcf('Man(a1-P-6)Man')
    assert canonicalize_iupac("""<?xml version="1.0" encoding="UTF-8"?>
<sugar version="1.0">
  <residues>
    <basetype id="1" anomer="b" superclass="hex" ringStart="1" ringEnd="5" name="b-dglc-HEX-1:5">
      <stemtype id="1" type="dglc" />
    </basetype>
    <basetype id="2" anomer="b" superclass="hex" ringStart="1" ringEnd="5" name="b-dglc-HEX-1:5">
      <stemtype id="1" type="dglc" />
    </basetype>
    <basetype id="3" anomer="b" superclass="hex" ringStart="1" ringEnd="5" name="b-dglc-HEX-1:5">
      <stemtype id="1" type="dglc" />
    </basetype>
    <basetype id="4" anomer="b" superclass="hex" ringStart="1" ringEnd="5" name="b-dglc-HEX-1:5">
      <stemtype id="1" type="dglc" />
    </basetype>
    <basetype id="5" anomer="b" superclass="hex" ringStart="1" ringEnd="5" name="b-dglc-HEX-1:5">
      <stemtype id="1" type="dglc" />
    </basetype>
    <substituent id="6" name="amino" />
    <basetype id="7" anomer="b" superclass="hex" ringStart="1" ringEnd="5" name="b-dglc-HEX-1:5">
      <stemtype id="1" type="dglc" />
    </basetype>
  </residues>
  <linkages>
    <connection id="1" parent="1" child="2">
      <linkage id="1" parentType="o" childType="d">
        <parent pos="3" />
        <child pos="1" />
      </linkage>
    </connection>
    <connection id="2" parent="1" child="3">
      <linkage id="2" parentType="o" childType="d">
        <parent pos="6" />
        <child pos="1" />
      </linkage>
    </connection>
    <connection id="3" parent="3" child="4">
      <linkage id="3" parentType="o" childType="d">
        <parent pos="6" />
        <child pos="1" />
      </linkage>
    </connection>
    <connection id="4" parent="4" child="5">
      <linkage id="4" parentType="o" childType="d">
        <parent pos="3" />
        <child pos="1" />
      </linkage>
    </connection>
    <connection id="5" parent="5" child="6">
      <linkage id="5" parentType="d" childType="n">
        <parent pos="2" />
        <child pos="1" />
      </linkage>
    </connection>
    <connection id="6" parent="4" child="7">
      <linkage id="6" parentType="o" childType="d">
        <parent pos="6" />
        <child pos="1" />
      </linkage>
    </connection>
  </linkages>
</sugar>""") == "GlcN(b1-3)[Glc(b1-6)]Glc(b1-6)Glc(b1-6)[Glc(b1-3)]Glc"
    assert canonicalize_iupac("""RES
1b:a-dman-OCT-2:6|1:a|2:keto|3:d
2b:a-dman-OCT-2:6|1:a|2:keto|3:d
3b:a-dman-OCT-2:6|1:a|2:keto|3:d
LIN
1:1o(8+2)2d
2:2o(8+2)3d""") == "Kdo(a2-8)Kdo(a2-8)Kdo"
    assert canonicalize_iupac(
        "(N(N(H(H(N(H)))(H(N(H(A)))))))") == "Neu5Ac(a2-3/6)Gal(b1-3/4)GlcNAc(b1-2)Man(a1-3/6)[Gal(b1-3/4)GlcNAc(b1-2)Man(a1-3/6)]Man(b1-4)GlcNAc(b1-4)GlcNAc"
    assert canonicalize_iupac(
        "(N(F)(N(H(H(N(H(A))))(H(N(H(F)))))))") == "Fuc(a1-2)Gal(b1-3/4)GlcNAc(b1-2)Man(a1-3/6)[Neu5Ac(a2-3/6)Gal(b1-3/4)GlcNAc(b1-2)Man(a1-3/6)]Man(b1-4)GlcNAc(b1-4)[Fuc(a1-6)]GlcNAc"
    assert canonicalize_iupac(
        "(N(N(H(H(N(H(G))))(H(N(H(A)))))))") == "Neu5Ac(a2-3/6)Gal(b1-3/4)GlcNAc(b1-2)Man(a1-3/6)[Neu5Gc(a2-3/6)Gal(b1-3/4)GlcNAc(b1-2)Man(a1-3/6)]Man(b1-4)GlcNAc(b1-4)GlcNAc"
    assert canonicalize_iupac(
        "(N(F)(N(H(H(N(H)))(H(N(H(A))))(N))))") == "Neu5Ac(a2-3/6)Gal(b1-3/4)GlcNAc(b1-2)Man(a1-3/6)[Gal(b1-3/4)GlcNAc(b1-2)Man(a1-3/6)][GlcNAc(b1-4)]Man(b1-4)GlcNAc(b1-4)[Fuc(a1-6)]GlcNAc"
    assert canonicalize_iupac(
        "(N(N(H(H(H(H)))(H(H)(H(H))))))") == "Man(a1-2/3/6)Man(a1-2/3/6)Man(a1-3/6)[Man(a1-2/3/6)Man(a1-2/3/6)[Man(a1-2/3/6)]Man(a1-3/6)]Man(b1-4)GlcNAc(b1-4)GlcNAc"
    assert canonicalize_iupac(
        "(N(F)(F)(N(H(H(N(H(A(A)))))(H(N(H))))))") == "Neu5Ac(a2-8)Neu5Ac(a2-3/6)Gal(b1-3/4)GlcNAc(b1-2)Man(a1-3/6)[Gal(b1-3/4)GlcNAc(b1-2)Man(a1-3/6)]Man(b1-4)GlcNAc(b1-4)[Fuc(a1-3)][Fuc(a1-6)]GlcNAc"
    assert pglyco_to_iupac("(N(N(H)))") == "Man(b1-4)GlcNAc(b1-4)GlcNAc"
    with pytest.raises(ValueError, match = 'not a well-formed'):
        pglyco_to_iupac("(N(X))")
    with pytest.raises(ValueError, match = 'more than one pGlyco tree'):  # the trailing tree would otherwise be dropped silently
        pglyco_to_iupac("(N(N))(N)")
    # Test StrucGP structure codes, whose child order gives the Man(a1-3) arm before the Man(a1-6) arm
    assert strucgp_to_iupac("A2B2C1cba") == "Man(b1-4)GlcNAc(b1-4)GlcNAc"
    assert canonicalize_iupac("A2B2C1D1E1F1fedD1E1F1feE1F1fedcba") == "Man(a1-2)Man(a1-2)Man(a1-3)[Man(a1-2)Man(a1-3)[Man(a1-2)Man(a1-6)]Man(a1-6)]Man(b1-4)GlcNAc(b1-4)GlcNAc"
    assert canonicalize_iupac("A2B2C1D1E2edD1E1eE1edcba") == "GlcNAc(b1-2)Man(a1-3)[Man(a1-3)[Man(a1-6)]Man(a1-6)]Man(b1-4)GlcNAc(b1-4)GlcNAc"
    assert canonicalize_iupac(
        "A2B2C1D1E2F1G3gfF3fedD1E2F1G3gfeE2F1G3gfedcbB5ba") == "Neu5Ac(a2-3/6)Gal(b1-3/4)[Neu5Ac(a2-6)]GlcNAc(b1-2)Man(a1-3)[Neu5Ac(a2-3/6)Gal(b1-3/4)GlcNAc(b1-2)[Neu5Ac(a2-3/6)Gal(b1-3/4)GlcNAc(b1-6)]Man(a1-6)]Man(b1-4)GlcNAc(b1-4)[Fuc(a1-6)]GlcNAc"
    assert canonicalize_iupac(
        "A2B2C1D1E2F2G3gfedD2dD1E2F1fF5fedcba") == "Neu5Ac(a2-3/6)GalNAc(b1-4)GlcNAc(b1-2)Man(a1-3)[Fuc(a1-3/4)[Gal(b1-3/4)]GlcNAc(b1-2)Man(a1-6)][GlcNAc(b1-4)]Man(b1-4)GlcNAc(b1-4)GlcNAc"
    assert canonicalize_iupac("A2B2C1D1dcbB5ba") == "Man(a1-3/6)Man(b1-4)GlcNAc(b1-4)[Fuc(a1-6)]GlcNAc"  # a lone arm stays open
    for bad in ["A2B2C1cb", "A2B2C1cbaA2a", "A2C1ca"]:
        with pytest.raises(ValueError, match = 'StrucGP'):
            strucgp_to_iupac(bad)
    assert canonicalize_iupac("G00606LX") == "Fuc(a1-3)[Gal(b1-4)]GlcNAc(b1-2)[Fuc(a1-3)[Gal(b1-4)]GlcNAc(b1-4)]Man(a1-3)[Fuc(a1-3)[Gal(b1-4)]GlcNAc(b1-2)[Fuc(a1-3)[Gal(b1-4)]GlcNAc(b1-6)]Man(a1-6)]Man(b1-4)GlcNAc(b1-4)[Fuc(a1-6)]GlcNAc"
    # Test SMILES, written by other toolkits so that atom order, ring digits and branch order differ from our own writer
    assert canonicalize_iupac(
        "O1[C@H](CO)[C@@H](O)[C@H](O)[C@@H](O)[C@H]1O[C@@]2(O[C@@H]([C@@H](O)[C@@H]2O)CO)CO") == "Fruf(b2-1)Glc"  # sucrose, as IUPAC writes it (2-Carb-36.2)
    assert canonicalize_iupac(
        "OC[C@H]1O[C@@H](O[C@H]2[C@H](O)[C@@H](O)C(O)O[C@@H]2CO)[C@H](O)[C@@H](O)[C@H]1O") == "Gal(b1-4)Glc"
    assert canonicalize_iupac(
        "CC(=O)N[C@H]1C(O)O[C@H](CO)[C@@H](O[C@@H]2O[C@H](CO)[C@H](O)[C@H](O)[C@H]2O)[C@@H]1O") == "Gal(b1-4)GlcNAc"
    assert canonicalize_iupac(
        "CC(=O)N[C@H]1[C@H](O[C@H]2[C@H](O)[C@@H](NC(C)=O)C(O)O[C@@H]2CO)O[C@H](CO)[C@@H](O)[C@@H]1O") == "GlcNAc(b1-4)GlcNAc"
    assert canonicalize_iupac(
        "CC(=O)N[C@H]1[C@H]([C@H](O)[C@H](O)CO)O[C@@](O[C@H]2[C@@H](O)[C@@H](CO)O[C@@H](O[C@H]3[C@H](O)[C@@H](O)C(O)O[C@@H]3CO)[C@@H]2O)(C(=O)O)C[C@@H]1O") == "Neu5Ac(a2-3)Gal(b1-4)Glc"
    assert canonicalize_iupac(
        "CC(=O)N[C@H]1C(O)O[C@H](CO)[C@@H](O[C@@H]2O[C@H](CO)[C@H](O)[C@H](O)[C@H]2O)[C@@H]1O[C@@H]1O[C@@H](C)[C@@H](O)[C@@H](O)[C@@H]1O") == "Fuc(a1-3)[Gal(b1-4)]GlcNAc"
    assert canonicalize_iupac(
        "CC(=O)N[C@H]1[C@H](O[C@H]2[C@H](O)[C@@H](NC(C)=O)C(O)O[C@@H]2CO)O[C@H](CO)[C@@H](O[C@@H]2O[C@H](CO[C@H]3O[C@H](CO)[C@@H](O)[C@H](O)[C@@H]3O)[C@@H](O)[C@H](O[C@H]3O[C@H](CO)[C@@H](O)[C@H](O)[C@@H]3O)[C@@H]2O)[C@@H]1O") == "Man(a1-3)[Man(a1-6)]Man(b1-4)GlcNAc(b1-4)GlcNAc"
    assert canonicalize_iupac(
        "O=C(O)[C@@H]1OC(O)[C@H](OS(=O)(=O)O)[C@@H](O)[C@@H]1O[C@H]1O[C@H](COS(=O)(=O)O)[C@@H](O)[C@H](O)[C@H]1NS(=O)(=O)O") == "GlcNS6S(a1-4)IdoA2S"
    assert canonicalize_iupac(
        "O=C(O)C1(O)C[C@@H](O[C@]2(C(=O)O)C[C@@H](O)[C@@H](O)[C@@H]([C@H](O)CO)O2)[C@@H](O)[C@@H]([C@H](O)CO)O1") == "Kdo(a2-4)Kdo"
    assert canonicalize_iupac(
        "OC[C@H](O)[C@H]1O[C@H](O[C@H]2[C@H](O)[C@@H](CO)OC(O)[C@@H]2O)[C@@H](O)[C@@H](O)[C@@H]1O") == "LDManHep(a1-3)Glc"
    assert canonicalize_iupac(
        "C[C@@H]1OC(O)[C@H](O)[C@H](O)[C@H]1O[C@@H]1O[C@@H]([C@H](O)CO)[C@H](O)[C@H]1O") == "Galf(b1-4)Rha"
    assert canonicalize_iupac(
        "O=P(O)(O)OC[C@H]1O[C@H](O[C@@H]2C(O)O[C@H](CO)[C@@H](O)[C@@H]2O)[C@@H](O)[C@@H](O)[C@@H]1O") == "Man6P(a1-2)Man"
    # Test raised errors
    with pytest.raises(ValueError, match = "Mismatching brackets in formatted glycan string"):
        canonicalize_iupac("Fuc(a1-3)[Gal(b1-4)Glc-ol")
    for stray in ["Gal(b1-4)GlcNAc(b1-2)Man(a1-3)[Gal(b1-4)GlcNAc(b1-2)]Man(a1-6)]Man(b1-4)GlcNAc(b1-4)GlcNAc", "Gal(b1-4)GlcNAc(b1-2)Man(a1-3)[Gal(b1-4)[GlcNAc(b1-2)Man(a1-6)]Man(b1-4)GlcNAc(b1-4)GlcNAc"]:  # the graph round trip dropped the stray ']' (wrong topology) or raised IndexError on the extra '['
        with pytest.raises(ValueError, match = "Mismatching brackets in formatted glycan string"):
            canonicalize_iupac(stray)
    for stray in ["Gal(b1-3", "Gal(b1-3)GalNAc)", "Galb1-3)GalNAc"]:
        with pytest.raises(ValueError, match = "Mismatching parentheses in formatted glycan string"):
            canonicalize_iupac(stray)
    with pytest.raises(ValueError):  # empty cells/NaN have to be filtered out first
        canonicalize_iupac("")
    for comp in ["HexNAc(4)Hex(5)Fuc(1)NeuAc(2)", "Hex(5)HexNAc(4)dHex(1)NeuAc(2)", "{Hex:5; HexNAc:4; NeuAc:2}"]:  # Byonic/MSFragger and GlycReSoft compositions crashed or became '{Hex5}HexNAc4'
        with pytest.raises(ValueError, match = "canonicalize_composition"):
            canonicalize_iupac(comp)
    assert canonicalize_iupac("A2G2S(6)") == "Neu5Ac(a2-6)Gal(b1-3/4)GlcNAc(b1-2)Man(a1-3/6)[Gal(b1-3/4)GlcNAc(b1-2)Man(a1-3/6)]Man(b1-4)GlcNAc(b1-4)GlcNAc"  # Oxford, not a Byonic composition
    with pytest.raises(ValueError):
        canonicalize_iupac(float('nan'))
    # A residue glycowork does not know stays a residue, so an error downstream names it as written: a modification carries no anomer, and an aglycone
    # hangs off position 1, an unknown one, or is marked by CSDB's missing anomer
    assert canonicalize_iupac('Gal(b1-4)Glx') == 'Gal(b1-4)Glx' and canonicalize_iupac('Glx(b1-4)Glc') == 'Glx(b1-4)Glc'
    assert canonicalize_iupac('GlcNAz(b1-4)GlcNAz') == 'GlcNAz(b1-4)GlcNAz'
    assert canonicalize_iupac('Ac(1-5)aXNeup(2-3)bDGalp(1-3)[Ac(1-5)aXNeup(2-6),Ac(1-2)]aDGalpN(1-3)xDSer?') == 'Neu5Ac(a2-3)Gal(b1-3)[Neu5Ac(a2-6)]GalNAc1Ser'
    assert canonicalize_iupac('Ac(1-4)aDFucp(1-3)xXMyricetin?') == 'D-Fuc1Myricetin4Ac' and canonicalize_iupac('Gal(b1-4)Glc(b1-1)Cer') == 'Gal(b1-4)Glc1Cer'


KNOWN = [
    ('Gal(b1-4)Glc', 'OC1O[C@H](CO)[C@@H](O[C@@H]2O[C@H](CO)[C@H](O)[C@H](O)[C@H]2O)[C@H](O)[C@H]1O'),
    ('GlcNAc(b1-4)GlcNAc', 'OC1O[C@H](CO)[C@@H](O[C@@H]2O[C@H](CO)[C@@H](O)[C@H](O)[C@H]2NC(C)=O)[C@H](O)[C@H]1NC(C)=O'),
    ('Neu5Ac(a2-3)Gal(b1-4)Glc', 'OC1O[C@H](CO)[C@@H](O[C@@H]2O[C@H](CO)[C@H](O)[C@H](O[C@]3(C(=O)O)C[C@H](O)[C@@H](NC(C)=O)[C@H]([C@H](O)[C@H](O)CO)O3)[C@H]2O)[C@H](O)[C@H]1O'),
    ('Neu5Gc(a2-6)GalNAc', 'OC1O[C@H](CO[C@]2(C(=O)O)C[C@H](O)[C@@H](NC(=O)CO)[C@H]([C@H](O)[C@H](O)CO)O2)[C@H](O)[C@H](O)[C@H]1NC(C)=O'),
    ('Man(a1-3)[Man(a1-6)]Man(b1-4)GlcNAc(b1-4)GlcNAc', 'OC1O[C@H](CO)[C@@H](O[C@@H]2O[C@H](CO)[C@@H](O[C@@H]3O[C@H](CO[C@H]4O[C@H](CO)[C@@H](O)[C@H](O)[C@@H]4O)[C@@H](O)[C@H](O[C@H]4O[C@H](CO)[C@@H](O)[C@H](O)[C@@H]4O)[C@@H]3O)[C@H](O)[C@H]2NC(C)=O)[C@H](O)[C@H]1NC(C)=O'),
    ('Neu5Ac(a2-3)Gal(b1-4)[Fuc(a1-3)]GlcNAc(b1-3)Gal(b1-4)Glc', 'OC1O[C@H](CO)[C@@H](O[C@@H]2O[C@H](CO)[C@H](O)[C@H](O[C@@H]3O[C@H](CO)[C@@H](O[C@@H]4O[C@H](CO)[C@H](O)[C@H](O[C@]5(C(=O)O)C[C@H](O)[C@@H](NC(C)=O)[C@H]([C@H](O)[C@H](O)CO)O5)[C@H]4O)[C@H](O[C@@H]4O[C@@H](C)[C@@H](O)[C@@H](O)[C@@H]4O)[C@H]3NC(C)=O)[C@H]2O)[C@H](O)[C@H]1O'),
    ('Fuc(a1-2)Gal', 'OC1O[C@H](CO)[C@H](O)[C@H](O)[C@H]1O[C@@H]2O[C@@H](C)[C@@H](O)[C@@H](O)[C@@H]2O'),
    ('GlcA(b1-3)Gal', 'OC1O[C@H](CO)[C@H](O)[C@H](O[C@@H]2O[C@H](C(=O)O)[C@@H](O)[C@H](O)[C@H]2O)[C@H]1O'),
    ('IdoA2S(a1-4)GlcNS6S', 'OC1O[C@H](COS(=O)(=O)O)[C@@H](O[C@@H]2O[C@@H](C(=O)O)[C@@H](O)[C@H](O)[C@H]2OS(=O)(=O)O)[C@H](O)[C@H]1NS(=O)(=O)O'),
    ('Gal6S(b1-4)Glc', 'OC1O[C@H](CO)[C@@H](O[C@@H]2O[C@H](COS(=O)(=O)O)[C@H](O)[C@H](O)[C@H]2O)[C@H](O)[C@H]1O'),
    ('GlcNAc6S(b1-4)GlcA', 'OC1O[C@H](C(=O)O)[C@@H](O[C@@H]2O[C@H](COS(=O)(=O)O)[C@@H](O)[C@H](O)[C@H]2NC(C)=O)[C@H](O)[C@H]1O'),
    ('Kdo(a2-4)Kdo', 'OC1(C(=O)O)C[C@@H](O[C@]2(C(=O)O)C[C@@H](O)[C@@H](O)[C@@H]([C@H](O)CO)O2)[C@@H](O)[C@@H]([C@H](O)CO)O1'),
    ('LDManHep(a1-3)Glc', 'OC1O[C@H](CO)[C@@H](O)[C@H](O[C@H]2O[C@H]([C@@H](O)CO)[C@@H](O)[C@H](O)[C@@H]2O)[C@H]1O'),
    ('DDManHep(a1-5)Kdo', 'OC1(C(=O)O)C[C@@H](O)[C@@H](O[C@H]2O[C@H]([C@H](O)CO)[C@@H](O)[C@H](O)[C@@H]2O)[C@@H]([C@H](O)CO)O1'),
    ('Galf(b1-4)Rha', 'OC1O[C@@H](C)[C@H](O[C@@H]2O[C@@H]([C@H](O)CO)[C@H](O)[C@H]2O)[C@@H](O)[C@H]1O'),
    ('Fruf(b2-1)Glc', 'O([C@]2(CO)O[C@H](CO)[C@@H](O)[C@@H]2O)C1O[C@H](CO)[C@@H](O)[C@H](O)[C@H]1O'),
    ('Glc(a1-1)Glc', 'O([C@H]2O[C@H](CO)[C@@H](O)[C@H](O)[C@H]2O)C1O[C@H](CO)[C@@H](O)[C@H](O)[C@H]1O'),
    ('Man1P(a1-6)Man', 'OC1O[C@H](COP(=O)(O)O[C@H]2O[C@H](CO)[C@@H](O)[C@H](O)[C@@H]2O)[C@@H](O)[C@H](O)[C@@H]1O'),
    ('Ins', 'O[C@@H]1[C@H](O)[C@H](O)[C@@H](O)[C@H](O)[C@H]1O'),
    ('GlcN(a1-6)Ins', 'O[C@@H]1[C@H](O)[C@H](O)[C@@H](O)[C@H](O)[C@H]1O[C@H]2O[C@H](CO)[C@@H](O)[C@H](O)[C@H]2N'),
    ('Glc-ol', 'OC[C@H](O)[C@@H](O)[C@H](O)[C@H](O)CO'),
    ('Gal(b1-4)Glc-ol', 'OC[C@H](O)[C@@H](O)[C@H](O[C@@H]2O[C@H](CO)[C@H](O)[C@H](O)[C@H]2O)[C@H](O)CO'),
    ('Pse5Ac7Ac(a2-6)GlcNAc', 'OC1O[C@H](CO[C@@]2(C(=O)O)C[C@H](O)[C@H](NC(C)=O)[C@H]([C@@H](NC(C)=O)[C@@H](O)C)O2)[C@@H](O)[C@H](O)[C@H]1NC(C)=O'),  # L-manno, so alpha is the mirror of Neu5Ac's
    ('3,6-Anhydro-L-Gal(a1-3)Gal', 'OC1O[C@H](CO)[C@H](O)[C@H](O[C@@H]2O[C@@H](CO%52)[C@@H](O)[C@@H]%52[C@@H]2O)[C@H]1O'),
    ('L-4dThrHexA4en(a1-4)GlcNAc', 'OC1O[C@H](CO)[C@@H](O[C@@H]2OC(C(=O)O)=C[C@H](O)[C@H]2O)[C@H](O)[C@H]1NC(C)=O'),
    ('DDGalHep(a1-3)Glc', 'OC1O[C@H](CO)[C@@H](O)[C@H](O[C@H]2O[C@H]([C@H](O)CO)[C@H](O)[C@H](O)[C@H]2O)[C@H]1O'),
    ('Gal(a1-4)Glc-onic', 'OC(=O)[C@H](O)[C@@H](O)[C@H](O[C@H]2O[C@H](CO)[C@H](O)[C@H](O)[C@H]2O)[C@H](O)CO'),
    ('GlcN(a1-6)Ins1P', 'OP(=O)(O)O[C@@H]1[C@H](O)[C@H](O)[C@@H](O)[C@H](O)[C@H]1O[C@H]2O[C@H](CO)[C@@H](O)[C@H](O)[C@H]2N'),
    ('QuiNAc4NAc(b1-4)Glc', 'OC1O[C@H](CO)[C@@H](O[C@@H]2O[C@H](C)[C@@H](NC(C)=O)[C@H](O)[C@H]2NC(C)=O)[C@H](O)[C@H]1O'),
    ('Tyv(a1-3)Man', 'OC1O[C@H](CO)[C@@H](O)[C@H](O[C@H]2O[C@H](C)[C@@H](O)C[C@@H]2O)[C@@H]1O'),
    ('D-Fuc(a1-2)Gal', 'OC1O[C@H](CO)[C@H](O)[C@H](O)[C@H]1O[C@H]2O[C@H](C)[C@H](O)[C@H](O)[C@H]2O'),
    ('Xyl(b1-4)Hex', 'OC1OC(CO)C(O[C@@H]2OC[C@@H](O)[C@H](O)[C@H]2O)C(O)C1O'),
    ('Gal4Pyr6Pyr(b1-4)Glc', 'OC1O[C@H](CO)[C@@H](O[C@@H]2O[C@H](CO%52)[C@H](OC%52(C)C(=O)O)[C@H](O)[C@H]2O)[C@H](O)[C@H]1O'),
    ('ManNAcA(b1-4)GlcNAc', 'OC1O[C@H](CO)[C@@H](O[C@@H]2O[C@H](C(=O)O)[C@@H](O)[C@H](O)[C@@H]2NC(C)=O)[C@H](O)[C@H]1NC(C)=O'),
    ('Neu5Ac(a2-8)Neu5Ac(a2-3)Gal', 'OC1O[C@H](CO)[C@H](O)[C@H](O[C@]2(C(=O)O)C[C@H](O)[C@@H](NC(C)=O)[C@H]([C@H](O)[C@H](O[C@]3(C(=O)O)C[C@H](O)[C@@H](NC(C)=O)[C@H]([C@H](O)[C@H](O)CO)O3)CO)O2)[C@H]1O'),
]
IP3 = '[C@H]1([C@@H]([C@H]([C@@H]([C@H]([C@@H]1OP(=O)(O)O)O)OP(=O)(O)O)OP(=O)(O)O)O)O'  # 1D-myo-inositol 1,4,5-trisphosphate


@pytest.mark.parametrize('glycan, expected', KNOWN)
def test_known_structures(glycan, expected):
    assert glycan_to_smiles(glycan) == expected


@pytest.mark.parametrize('glycan, expected', KNOWN)
def test_known_structures_parse(glycan, expected):
    Chem = pytest.importorskip('rdkit.Chem')
    assert Chem.MolFromSmiles(expected) is not None


def test_templates_are_well_formed():
    for name, (template, tag, hetero) in SKELETONS.items():
        assert tag in ('', '@'), name
        assert template.count('{r}') in (0, 2), name
        assert set(int(p) for p in re.findall(r'\{p(\d)\}', template)) == set(hetero), name
        assert template.count('(') == template.count(')'), name
    for name, (template, hetero) in ALDITOLS.items():
        assert '{r}' not in template and '{a}' not in template, name
        assert set(int(p) for p in re.findall(r'\{p(\d)\}', template)) == set(hetero), name
    for name in ENANTIOMER:
        assert name in SKELETONS, name


def test_every_skeleton_builds():
    Chem = pytest.importorskip('rdkit.Chem')
    for name in SKELETONS:
        donor = _anomeric_position(name)
        for anomer in ('a', 'b', '?') if donor else ('?',):
            smiles = glycan_to_smiles(name) if anomer == '?' else glycan_to_smiles(f'{name}({anomer}{donor}-4)Glc')
            assert Chem.MolFromSmiles(smiles) is not None, (name, anomer)
    for name in ALDITOLS:
        assert Chem.MolFromSmiles(glycan_to_smiles(f'{name}-ol')) is not None, name
    same = lambda first, second: Chem.CanonSmiles(glycan_to_smiles(first)) == Chem.CanonSmiles(glycan_to_smiles(second))
    for anomer in 'ab':  # a systematic name is built from configurations alone, so it has to agree with every named skeleton it equals
        for config in ['All', 'Alt', 'Glc', 'Man', 'Gul', 'Ido', 'Gal', 'Tal']:
            assert same(f'L-{config}Hex({anomer}1-4)Glc', f'L-{config}({anomer}1-4)Glc') and same(f'D-{config}Hexf({anomer}1-4)Glc', f'D-{config}f({anomer}1-4)Glc'), config
        for systematic, named in [('L-6dGalHex', 'Fuc'), ('D-6dAraHex', 'Oli'), ('D-3,6dXylHex', 'Abe'), ('D-3,6dXylHexf', 'Abef'), ('D-6dManHex4N', 'Per'), ('D-AraPenf', 'D-Araf'),
                                  ('D-3dManOct-ulosonic', 'Kdo'), ('DD-3,9dGalNon5NAc7NAc-ulosonic', 'Leg5Ac7Ac'), ('LL-3,9dManNon5NAc7NAc-ulosonic', 'Pse5Ac7Ac'),
                                  ('LD-3,9dGalNon5NAc7NAc-ulosonic', '8eLeg5Ac7Ac'), ('D-3dLyxHep-ulosaric', 'Dha'), ('D-6dManHex', 'D-Rha')]:
            assert same(f'{systematic}({anomer}{_anomeric_position(named)}-4)Glc', f'{named}({anomer}{_anomeric_position(named)}-4)Glc'), systematic
    assert same('Glc-ol', 'L-Gul-ol') and same('2,5-Anhydro-Tal-ol', '2,5-Anhydro-D-Alt-ol') and same('1,5-Anhydro-Man-ol', '2,6-Anhydro-Man-ol')  # one alditol, numbered from either end


def test_every_substituent_builds():
    Chem = pytest.importorskip('rdkit.Chem')
    for name, (on_oxygen, on_nitrogen) in SUBSTITUENTS.items():
        if on_oxygen:
            assert Chem.MolFromSmiles(glycan_to_smiles(f'Gal6{name}' if name[0] != 'N' else f'Gal2{name}')) is not None, name
        if on_nitrogen:
            assert Chem.MolFromSmiles(glycan_to_smiles(f'GlcN2{name}')) is not None, name


@pytest.mark.parametrize('glycan', ['GlcAAm', 'GlcAN', 'GlcA6Me'])
def test_carboxyl_derivatives_build(glycan):
    assert 'C(=O)' in glycan_to_smiles(glycan)


def test_anomers_differ_only_in_the_anomeric_center():
    for name, (template, tag, _) in SKELETONS.items():
        alpha, beta = template.replace('{a}', tag), template.replace('{a}', '@' if tag == '' else '')
        assert alpha.replace('@@', '@') == beta.replace('@@', '@'), name


def test_inositol_is_1D_myo():
    Chem = pytest.importorskip('rdkit.Chem')
    assert Chem.CanonSmiles(glycan_to_smiles('Ins1P4P5P')) == Chem.CanonSmiles(IP3)


def test_enantiomer_prefix_mirrors():
    Chem = pytest.importorskip('rdkit.Chem')
    mirrored = Chem.CanonSmiles(glycan_to_smiles('D-Fuc(a1-2)Gal').replace('@@', '\x00').replace('@', '@@').replace('\x00', '@'))
    assert mirrored == Chem.CanonSmiles(glycan_to_smiles('Fuc(a1-2)L-Gal'))
    from glycowork.motif.processing import COMMON_ENANTIOMER
    for prefixed, bare in COMMON_ENANTIOMER.items():  # a bare name is whichever enantiomer canonicalize_iupac strips the prefix from
        donor = _anomeric_position(bare)
        assert Chem.CanonSmiles(glycan_to_smiles(f'{bare}(b{donor}-4)Glc')) == Chem.CanonSmiles(glycan_to_smiles(f'{prefixed}(b{donor}-4)Glc')), bare


def test_atom_mapping_covers_every_atom():
    Chem = pytest.importorskip('rdkit.Chem')
    smiles, atoms = glycan_to_smiles('Neu5Ac(a2-3)Gal(b1-4)Glc', mapping = True)
    assert len(atoms) == Chem.MolFromSmiles(smiles).GetNumAtoms()
    assert sorted(Counter(atoms).values()) == [11, 11, 21]  # Glc, Gal, Neu5Ac
    assert smiles_to_iupac(glycan_to_smiles('ManNAcA(b1-4)GlcNAc')) == 'ManNAcA(b1-4)GlcNAc'


def test_token_splitting():
    assert _split_token('GlcNAc6S') == ('Glc', [(None, 'NAc'), (6, 'S')], '', '', ())
    assert _split_token('LDManHepOPEtN') == ('LDManHep', [(None, 'OPEtN')], '', '', ())
    assert _split_token('D-Fuc') == ('Fuc', [], 'D', '', ())
    assert _split_token('GlcNAc-ol') == ('Glc', [(None, 'NAc')], '', '-ol', ())
    assert _split_token('3,6-Anhydro-L-Gal2S') == ('Gal', [(2, 'S')], 'L', '', ((3, 6),))
    assert _split_token('D-6dXylHexNAc4Ulo') == ('6dXylHex4Ulo', [(None, 'NAc')], 'D', '', ())  # keto and ene positions belong to the skeleton
    assert _split_token('Glc2NAc3NAc-aric') == ('Glc', [(2, 'NAc'), (3, 'NAc'), (None, 'A')], '', '-onic', ())
    assert _split_token('DL-3,9dGalNon5NAc7NAc-ulosonic') == ('DL-3,9dGalNon', [(5, 'NAc'), (7, 'NAc')], '', '-ulosonic', ())
    assert _anomeric_position('Neu5Ac') == 2 and _anomeric_position('Glc') == 1 and _anomeric_position('Glc-ol') == 1 and _anomeric_position('Ins') is None


@pytest.mark.parametrize('glycan, message', [
    ('Sia(a2-3)Gal', 'wildcard'),
    ('Nonsense(b1-4)Glc', 'no skeleton'),
    ('Fru(b1-4)Glc', 'anomeric carbon'),
    ('{Fuc(a1-?)}Gal(b1-4)Glc', 'disconnected'),
    ('Nonsense-ol', 'no skeleton'),
    ('Ery', 'only exists as an alditol'),
    ('Sug2Ac(b1-4)Glc', 'wildcard'),
    ('D-ManPen(b1-4)Glc', 'configures 4 stereocentres but has 3'),
    ('D-6dLyxPen(b1-4)Glc', 'no position 6'),
    ('2,7-Anhydro-Kdo(a2-4)Glc', 'anomeric oxygen'),
    ('Gal(b1-3)3,6-Anhydro-Gal', 'no free positions 3 and 6'),
    ('Gal(b1-3)Ery', 'only exists as an alditol'),
    ('XylA', 'no primary alcohol to oxidize'),
    ('GlcA6S', 'not defined on the carboxyl'),
    ('Gal1Aep', 'cannot sit on the anomeric oxygen'),
    ('GlcN2Gro', 'not defined for the amine at position'),
    ('Fuc2Ac3Ac4AcNAc', 'nowhere to put'),
    ('Glc(b1-2)Glc1Pam(b1-4)Glc', 'already carries a group on its anomeric oxygen'),
    ('Ery(a1-3)Gal', 'only exists as an alditol'),
    ('Neu5Ac-ol', 'no open-chain form'),
    ('Ins(a1-4)Gal', 'no anomeric carbon'),
    ('Gal(b1-7)Glc', 'no free position 7'),
    ('Gal(b1-1)Glc(a1-1)Man', 'anomeric oxygen for both'),
    ('Glc7N', 'no free position 7'),
    ('Glc6S6P', 'no free position 6'),
    ('GlcOSOSOSOSOSOS', 'nowhere left to put'),
])
def test_refuses_what_it_cannot_build(glycan, message):
    with pytest.raises(GlycanSMILESError) as error:
        glycan_to_smiles(glycan)
    assert message in str(error.value)


def test_diester_linkage_leaves_from_the_substituent():
    assert glycan_to_smiles('Man6P') == 'OC1O[C@H](COP(=O)(O)O)[C@@H](O)[C@H](O)[C@@H]1O'
    assert glycan_to_smiles('Man6S') == 'OC1O[C@H](COS(=O)(=O)O)[C@@H](O)[C@H](O)[C@@H]1O'
    assert glycan_to_smiles('Gal(b1-6)Man6P') == 'OC1O[C@H](COP(=O)(O)O[C@@H]2O[C@H](CO)[C@H](O)[C@H](O)[C@H]2O)[C@@H](O)[C@H](O)[C@@H]1O'
    assert glycan_to_smiles('Gal(b1-6)Man6S') == 'OC1O[C@H](COS(=O)(=O)O[C@@H]2O[C@H](CO)[C@H](O)[C@H](O)[C@H]2O)[C@@H](O)[C@H](O)[C@@H]1O'
    assert glycan_to_smiles('GlcNAc(b1-6)Man6P').count('P') == 1


def test_stereocenters_of_substituents():
    Chem = pytest.importorskip('rdkit.Chem')
    from rdkit.Chem import rdCIPLabeler

    def cip(smiles):
        mol = Chem.MolFromSmiles(smiles)
        rdCIPLabeler.AssignCIPLabels(mol)
        return [atom.GetProp('_CIPCode') for atom in mol.GetAtoms() if atom.HasProp('_CIPCode')]

    assert cip(CERAMIDE) == ['S', 'R']  # D-erythro, (2S,3R)
    assert Chem.CanonSmiles(glycan_to_smiles('GlcNAc3Lac')) == Chem.CanonSmiles(glycan_to_smiles('MurNAc'))
    assert cip('C' + SUBSTITUENTS['NAla'][0]) == ['S'] and cip('C' + SUBSTITUENTS['NThr'][0]) == ['S',
                                                                                                  'R']  # L-Ala, L-Thr


def test_uronic_derivatives_leave_other_carboxyls_alone():
    assert glycan_to_smiles('GlcA3Lac6Me').count('C(=O)OC') == 1
    assert glycan_to_smiles('KdoAN').count('C(=O)N') == 1
    assert glycan_to_smiles('Neu5NSuc1Me').count('C(=O)OC') == 1


@pytest.mark.parametrize('glycan', ['GlcNAc1N', 'Glc1NAc', 'Gal6F(b1-4)Glc', 'Glc6SH', 'Vio4NBut', 'GlcNPam',
                                    'Gal(b1-4)GlcNAc1N', 'Fuc(a1-3)[Gal(b1-4)]Glc-ol', 'Gal(b1-3)GlcNAc1N-ol', 'Gal(b1-1)Rib-ol', 'QuiNAc(b1-2)1dEry-ol',
                                    'GlcA(b1-3)2,5-Anhydro-D-Alt-ol', '2,5-Anhydro-Man6S', '1,5-Anhydro-GlcNAc-ol', 'Glc(b1-3)1,5-Anhydro-Glc-onic',
                                    'Gal(a1-4)Glc-onic', 'L-Xyl1N4Me-onic', 'Glc2NAc3NAc-aric', '2,7-Anhydro-Kdo', '4,8-Anhydro-Kdo', '2,3-Anhydro-Man(b1-4)Glc',
                                    '6dAltNAc1PP4N(b1-5)Ribf1N', 'Gal1PGro(a1-4)Gal1PGro', 'Ara1P4N(b1-4)GlcN(a1-6)GlcN1P(b1-1)Ara4N', 'Glc(a1-4)Glc1N(a1-4)Qui',
                                    'Glc4Me(a1-4)Glc1F', 'Man(a1-3)Man(a1-4)GlcN(a1-6)Ins1P', 'Fruf(b2-1)[Gal6ulo(a1-6)]Glc', 'D-6dXylHexNAc4Ulo(a1-4)Glc',
                                    'D-3dThrHex-ulosonic(b2-2)Rha', 'DL-3,9dGalNon5NAc7NAc-ulosonic(a2-4)Glc', 'GalNAcAN(a1-3)Glc', 'GalA2N(a1-4)GalN'])
def test_round_trip_of_less_common_groups(glycan):
    smiles = glycan_to_smiles(glycan)
    assert glycan_to_smiles(smiles_to_iupac(
        smiles)) == smiles  # the same molecule, even where the name comes back as a synonym such as Vio4But


def test_smiles_d_arabinitol():
    # D-arabinitol is also D-lyxitol read from C5; IUPAC names it D-arabinitol (2-Carb-19.1), as df_glycan does, and only that numbering puts the phosphodiester of D-Ara1P-ol(1-3)Rha on C1
    assert smiles_to_iupac(glycan_to_smiles('D-Ara-ol')) == 'D-Ara-ol'
    for glycan in ['Man(a1-5)D-Ara-ol', 'Gal(b1-1)D-Ara-ol', 'D-Ara1P-ol(1-3)Rha', 'Rha(a1-2)D-Ara1P-ol(1-3)Rha']:  # df_glycan glycans, the last two crashed
        assert smiles_to_iupac(glycan_to_smiles(glycan)) == glycan
    assert smiles_to_iupac(glycan_to_smiles('Xyl(b1-3)Lyx-ol')) == 'Xyl(b1-3)D-Ara-ol'  # the same molecule
    assert smiles_to_iupac(glycan_to_smiles('Ara-ol')) == 'Ara-ol' and smiles_to_iupac(glycan_to_smiles('Gal-ol')) == 'Gal-ol'
    assert smiles_to_iupac('OC[C@@H](O)C(O)[C@H](O)CO') == 'D-Ara-ol' and smiles_to_iupac('OC[C@H](O)C(O)[C@@H](O)CO') == 'Ara-ol'  # C3 is no stereocenter, so ChEBI and RDKit leave it untagged
    assert smiles_to_iupac('O=C(O)[C@@H](O)C(O)[C@H](O)C(=O)O') == 'D-Ara-aric'
    for smiles in ['OC[C@@H](O)C(O)[C@@H](O)CO', 'OC[C@@H](O)C(O)[C@H](O)COP(=O)(O)O']:  # here it is one: ribitol or xylitol, D-arabinitol or D-lyxitol 5-phosphate
        with pytest.raises(GlycanSMILESError):
            smiles_to_iupac(smiles)


@pytest.mark.parametrize('smiles, expected', [
    ('O=C[C@H](O)[C@@H](O)[C@H](O)[C@H](O)CO', 'Glc'),  # ChEBI and PubChem draw a free reducing end as its open aldehyde or ketone
    ('O=C[C@H](O)[C@@H](O)[C@@H](O)[C@H](O)CO', 'Gal'),
    ('C[C@H](O)[C@@H](O)[C@@H](O)[C@H](O)C=O', 'Fuc'),
    ('O=C(CO)[C@@H](O)[C@H](O)[C@H](O)CO', 'Fru'),
    ('O=C(CO)[C@@H](O)[C@H](O)[C@H](O)COP(=O)(O)O', 'Fruf6P'),  # O6 is taken, so only the furanose closes
    ('O=C(O)C(=O)C[C@@H](O)[C@@H](O)[C@H](O)[C@H](O)CO', 'Kdo'),
    ('O=C[C@H](O)[C@@H](O)[C@H](O)[C@H](O)CO[C@H]1OC[C@@H](O)[C@H](O)[C@H]1O', 'Xyl(a1-6)Glc'),
    ('O=C(CO)[C@H](O)[C@H](O)[C@H](O)COP(=O)(O)O', 'Psif6P'),
    ('O=P(O)(O)OC[C@H]1OC(O)(CO)[C@@H](O)[C@H]1O', 'Tagf6P'),
    ('O=C(CO)[C@@H](O)[C@H](O)[C@@H](O)COP(=O)(O)O', 'Sorf6P'),
    ('O=CC[C@H](O)[C@H](O)COP(=O)(O)O', 'D-2dEryPenf5P'),  # deoxyribose 5-phosphate
    ('C[C@H](O)[C@@H](O)[C@@H](O)C(=O)CO', 'L-6dTagf'),  # fuculose
    ('O=C(O)C(=O)C[C@H](O)[C@H](O)CO', 'D-3dEryHex-ulosonic'),  # KDG
    ('OC[C@H]1OC(OC2O[C@H](CO)[C@@H](O)[C@H](O)[C@H]2O)[C@H](O)[C@@H](O)[C@@H]1O', 'Glc(?1-1)Glc'),  # trehalose without its anomers
    ('NCCOCCO[C@@H]1O[C@H](CO)[C@@H](O)[C@H](O)[C@H]1O', 'Glc'),  # an array linker, dropped by default
    ('CC(=O)N[C@H]1[C@@H](O[C@H](C)[C@H](NC(C)=O)C(=O)NC)O[C@H](CO)[C@H](O)[C@@H]1O', 'GalNAc'),  # on a peptide's threonine, which read as 4dThreNAc1NMe-onic
    ('CC(=O)N[C@@H]1[C@@H](O)[C@H](O)[C@@H](CO)O[C@H]1NC(=O)C[C@H](NC(=O)[C@H](C)N)C(=O)N[C@@H](C)C(=O)NCC(=O)O', 'GlcNAc'),  # on a peptide's asparagine
])
def test_smiles_as_databases_draw_them(smiles, expected):
    assert smiles_to_iupac(smiles) == expected and canonicalize_iupac(smiles) == expected


def test_smiles_atom_order_does_not_rename_a_non_reducing_sugar():
    Chem = pytest.importorskip('rdkit.Chem')
    glc, fru = 'O[C@H]2O[C@H](CO)[C@@H](O)[C@H](O)[C@H]2O', 'OC[C@H]1O[C@@](CO)(%s)[C@@H](O)[C@@H]1O'
    for smiles, expected in [(fru % glc, 'Fruf(b2-1)Glc'),  # sucrose and nystose as IUPAC writes them (2-Carb-36.2, 37.1), from every atom order
                             (fru.replace('(CO)', '(CO[C@]3(CO[C@]4(CO)O[C@H](CO)[C@@H](O)[C@@H]4O)O[C@H](CO)[C@@H](O)[C@@H]3O)') % glc, 'Fruf(b2-1)Fruf(b2-1)Fruf(b2-1)Glc'),
                             (fru % glc.replace('(CO)', '(CO[C@H]3O[C@H](CO)[C@H](O)[C@H](O)[C@H]3O)'), 'Gal(a1-6)Glc(a1-2)Fruf'),  # raffinose (2-Carb-38.4)
                             ('OC[C@H]1O[C@H](O[C@H]2O[C@H](COP(=O)(O)O)[C@@H](O)[C@H](O)[C@H]2O)[C@H](O)[C@@H](O)[C@@H]1O', 'Glc(a1-1)Glc6P'),
                             ('OC[C@H]1O[C@H](O[C@@H]2O[C@H](CO)[C@@H](O)[C@H](O)[C@H]2O)[C@H](O)[C@@H](O)[C@@H]1O', 'Glc(b1-1)Glc'),
                             ('OC[C@H]1O[C@H](O[C@H]2O[C@H](CO)[C@@H](O)[C@H](O)[C@H]2N)[C@H](O)[C@@H](O)[C@@H]1O', 'Glc(a1-1)GlcN'),
                             ('O=P(O)(O[C@H]1O[C@H](CO)[C@@H](O)[C@H](OP(=O)(O)O)[C@H]1O)O[C@H]1O[C@H](COP(=O)(O)O)[C@@H](O)[C@H](O)[C@H]1O', 'Glc1P6P(a1-1)Glc3P'),  # a phosphodiester between both anomeric carbons
                             ('O=P(O)(O)OCC1OC(OC2OC(CO)C(O)C(O)C2O)C(O)C(O)C1O', 'Hex(?1-1)Hex6P')]:
        mol = Chem.MolFromSmiles(smiles)
        for start in range(mol.GetNumAtoms()):
            assert smiles_to_iupac(Chem.MolToSmiles(mol, rootedAtAtom = start, canonical = False)) == expected, start
    assert smiles_to_iupac(glycan_to_smiles('Man(a1-4)' * 60 + 'Man')) == 'Man(a1-4)' * 60 + 'Man'


def test_canonicalize_keeps_known_residues_at_the_reducing_end():
    for residue in ['Psi', 'Talf', 'ManHep', 'Quif', 'Glc']:  # glycowork knows their structure, whether or not a glycan in lib has them
        assert canonicalize_iupac(f'Glc(a1-1){residue}') == f'Glc(a1-1){residue}'
    assert canonicalize_iupac('Glc(b1-1)Cer') == 'Glc1Cer'
    for bridge in ['*S*', '*OO*', '*OCO*/3=O']:  # a thioglycoside, a peroxide, and a carbonate
        with pytest.raises(ValueError, match = 'is not supported'):
            wurcs_to_iupac(f'WURCS=2.0/1,2,1/[a1122h-1a_1-5]/1-1/a6-b1{bridge}')
    with pytest.raises(ValueError, match = 'is not supported'):  # two glucoses joined by a ferulate
        wurcs_to_iupac('WURCS=2.0/1,2,1/[a2122h-1b_1-5]/1-1/a6n1-b1n2*1OCC=^EC(CCCCCC$6/9)O*2/3=O')
    for glycan in ['Psi(?2-6)Psif', '[Talf(?1-3)Gal(b1-4)]Glc', '[3d6dHex(?1-3)]Man', 'Neu5Ac(a2-3)[4d6dHex(?1-?)]Gal(b1-4)Glc']:  # nor is a residue with an open anomer a substituent
        assert canonicalize_iupac(glycan) == glycan
    assert canonicalize_iupac('[Ac(?1-3)]Fruf') == 'Fruf3Ac'


def test_canonicalize_keeps_a_methylphosphate_on_one_position():
    for residue in ['Man6PMe', 'Man4PMe', 'Man2PMe', 'Man3PMe', 'ManOPMe', 'ManOPOMe']:  # a methylphosphodiester is one substituent, whether or not lib has that position
        assert canonicalize_iupac(residue) == residue
        assert glycan_to_composition(f'{residue}(a1-2)Man') == {'Hex': 2, 'Me': 1, 'P': 1}
    for residue in ['ManHep1Me4P', 'Gal1Me3P', 'Manf1Me5P', 'GlcN2Me3Me4P', 'ManMe6P']:  # a methyl of its own, placed or not, stays separate from the phosphate
        assert canonicalize_iupac(residue) == residue


def test_non_reducing_sugars_have_one_name_in_every_format():
    for wurcs, expected in [('2,2,1/[ha122h-2b_2-5][a2122h-1a_1-5]/1-2/a2-b1', 'Fruf(b2-1)Glc'), ('2,2,1/[a2122h-1a_1-5][ha122h-2b_2-5]/1-2/a1-b2', 'Fruf(b2-1)Glc'),  # sucrose in both residue orders
                            ('3,3,2/[ha122h-2b_2-5][a2122h-1a_1-5][a2112h-1a_1-5]/1-2-3/a2-b1_b6-c1', 'Gal(a1-6)Glc(a1-2)Fruf'), ('3,3,2/[a2122h-1a_1-5][ha122h-2b_2-5][a2112h-1a_1-5]/1-2-3/a1-b2_a6-c1', 'Gal(a1-6)Glc(a1-2)Fruf'),
                            ('2,3,2/[ha122h-2b_2-5][a2122h-1a_1-5]/1-1-2/a1-b2_a2-c1', 'Fruf(b2-1)Fruf(b2-1)Glc'),  # G11260CN, 1-kestose
                            ('2,2,1/[a2122h-1a_1-5][a2122h-1b_1-5]/1-2/a1-b1', 'Glc(b1-1)Glc'), ('2,2,1/[a2122h-1a_1-5][a2112h-1a_1-5]/1-2/a1-b1*OPO*/3O/3=O', 'Glc1P(a1-1)Gal'),
                            ('2,2,1/[a211h-1a_1-4][a211h-1a_1-5]/1-2/a1-b1', 'Araf(a1-1)Ara'), ('2,2,1/[a211h-1a_1-5][a211h-1a_1-4]/1-2/a1-b1', 'Araf(a1-1)Ara'),
                            ('2,2,1/[ha122h-2x_2-5][a2122h-1a_1-5]/1-2/a2-b1', 'Glc(a1-2)Fruf'),  # an unknown anomer stays at the reducing end, whose name does not state it
                            ('2,2,1/[h222h][a2112h-1x_1-5]/1-2/a1-b1', 'Gal(?1-1)Rib-ol'), ('2,2,1/[a2122h-1b_1-5][a2112h-1b_1-5]/1-2/a4-b1', 'Gal(b1-4)Glc')]:
        assert canonicalize_iupac('WURCS=2.0/' + wurcs) == expected
    glc, fru = 'a-dglc-HEX-1:5', 'b-dara-HEX-2:5|2:keto'
    assert canonicalize_iupac(f'RES\n1b:{glc}\n2b:{fru}\nLIN\n1:1o(1+2)2d') == canonicalize_iupac(f'RES\n1b:{fru}\n2b:{glc}\nLIN\n1:1o(2+1)2d') == 'Fruf(b2-1)Glc'
    for glycan in ['Fruf(b2-1)Glc', 'Glc(a1-2)Fruf', 'Gal(a1-6)[Fruf(b2-1)]Glc', 'Glc(a1-1)Glc']:  # a name keeps its order through WURCS and GlycoCT
        assert canonicalize_iupac(glycan_to_wurcs(glycan)) == canonicalize_iupac(glycan_to_glycoct(glycan)) == canonicalize_iupac(glycan)


@pytest.mark.parametrize('smiles', [
    'O=C[C@H](O)CO', 'O=C(CO)CO', 'OCC(O)C(O)C(O)C(O)C(O)CO',  # glyceraldehyde and dihydroxyacetone close no ring, a flat heptitol has no name; canonicalize_iupac returned 'O=CCOOCO' and the like
    'O=C[C@H](O)[C@@H](O)[C@@H](O)[C@H](O)C=O',  # a dialdose closes from either end
    'O=C[C@H](O)C(O)(CO)CO',  # open apiose has not chosen the configuration of its C3 yet
    'OCC[C@H]1N[C@H](CO)[C@@H](O)[C@@H]1O[C@@H]1O[C@H](CO)[C@@H](O)[C@H](O)[C@@H]1O',  # an iminosugar is no linker to drop
])
def test_smiles_without_a_name_raise(smiles):
    for read in (smiles_to_iupac, canonicalize_iupac):
        with pytest.raises(GlycanSMILESError):
            read(smiles)


def test_smiles_alditol_linked_from_its_last_carbon():
    # an alditol has no anomeric carbon, so the polyribitol phosphate of teichoic acids and the Hib capsule (PRP) leave it from C5; read from that end, it is the alditol numbered the other way
    Chem = pytest.importorskip('rdkit.Chem')
    # D-ribitol 5-phosphate is L-ribitol 1-phosphate (its enantiomer is D-ribitol 1-phosphate), D-glucitol from C6 is L-gulitol, L-arabinitol from C5 is L-lyxitol
    for glycan, renumbered in [('Ribf(b1-1)Rib5P-ol(5-3)Ribf', 'Ribf(b1-5)L-Rib1P-ol(1-3)Ribf'), ('Rib5P-ol(5-1)Rib5P-ol(5-1)Rib5P-ol', 'L-Rib1P-ol(1-5)L-Rib1P-ol(1-1)Rib5P-ol'),
                               ('Glc6P-ol(6-3)Gal', 'L-Gul1P-ol(1-3)Gal'), ('Ara-ol(5-1)Man4Ac6Ac', 'L-Lyx-ol(1-1)Man4Ac6Ac'), ('GlcNAc-ol(6-3)Gal', 'L-Gul5NAc-ol(1-3)Gal')]:
        assert Chem.CanonSmiles(glycan_to_smiles(glycan)) == Chem.CanonSmiles(glycan_to_smiles(renumbered)), glycan
    assert smiles_to_iupac(glycan_to_smiles('Ribf(b1-1)Rib5P-ol(5-3)Ribf')) == 'Ribf(b1-5)L-Rib1P-ol(1-3)Ribf'  # the reader, which goes by the atoms, agrees
    assert Chem.CanonSmiles(glycan_to_smiles('Ribf(b1-1)Rib5P-ol(5-3)Ribf')) != Chem.CanonSmiles(glycan_to_smiles('Ribf(b1-5)Rib1P-ol(1-3)Ribf'))  # not the enantiomeric ribitol
    assert IUPAC_to_SMILES(['Ribf(b1-1)Rib5P-ol(5-3)Ribf(b1-1)Rib5P-ol(5-3)Ribf'])[0] != ''  # df_glycan's Hib repeat, which came back empty
    # positions of the children move with it, also alternatives; unknown positions take the lowest free carbon of the alditol as it is written, not of the renumbered one
    for glycan, renumbered in [('Gal(b1-1/2)Rib5P-ol(5-3)Ribf', 'Gal(b1-5/4)L-Rib1P-ol(1-3)Ribf'), ('Ery-ol(4-1)Gal', 'L-Ery-ol(1-1)Gal'), ('Gal(b1-?)Rib5P-ol(5-3)Ribf', 'Gal(b1-2)Rib5P-ol(5-3)Ribf'),
                               ('RibOP-ol(5-3)Gal', 'Rib2P-ol(5-3)Gal'), ('Gal(b1-2)RibOP-ol(5-3)Gal', 'Gal(b1-2)Rib3P-ol(5-3)Gal'), ('Gal(b1-1)RibOP-ol(5-3)Gal', 'Gal(b1-1)Rib2P-ol(5-3)Gal'),
                               ('Gal(b1-2)GlcN-ol(6-3)Gal', 'Gal(b1-2)Glc3N-ol(6-3)Gal')]:
        assert Chem.CanonSmiles(glycan_to_smiles(glycan)) == Chem.CanonSmiles(glycan_to_smiles(renumbered)), glycan
    assert _alditol_from_last_carbon('D-Ara2Ac5P-ol', '5') == ('D-Lyx4Ac1P-ol', 5) and _alditol_from_last_carbon('GlcN-ol', '6') == ('L-GulN-ol', 6)
    for token, donor in [('Glc-ol', '5'), ('Glc-ol', '?'), ('Fuc-ol', '5'), ('Hex-ol', '6'), ('2,5-Anhydro-Man-ol', '6'), ('GlcA-ol', '6')]:  # not its last carbon, no Fischer sides to turn (Fuc-ol ends in a methyl, Hex-ol has no configuration), an anhydro bridge, a carboxyl
        assert _alditol_from_last_carbon(token, donor) is None
    for glycan in ['Ribf(b1-2)Rib-ol(3-5)Ribf', 'Fuc-ol(5-1)Gal', 'Hex-ol(6-3)Gal', '2,5-Anhydro-Man-ol(6-4)Glc', 'GlcA-ol(6-3)Gal']:  # from the middle of the chain, or a skeleton that cannot be renumbered
        with pytest.raises(GlycanSMILESError, match = 'rather than its anomeric carbon'):
            glycan_to_smiles(glycan)


def test_reading_does_not_depend_on_atom_order():
    Chem = pytest.importorskip('rdkit.Chem')
    for glycan in ['Gal4Pyr6Pyr(b1-3)Gal(b1-4)Glc', 'Neu5Ac(a2-3)Gal(b1-4)[Fuc(a1-3)]GlcNAc']:
        smiles = glycan_to_smiles(glycan)
        for _ in range(5):
            shuffled = Chem.MolToSmiles(Chem.MolFromSmiles(smiles), doRandom = True, canonical = False)
            assert smiles_to_iupac(shuffled) == smiles_to_iupac(smiles), shuffled
    for glycan in ['Gal(b1-3)[Fuc(a1-2)]GalNAc-ol', 'Rib5P-ol(1-5)Rib-ol', 'GlcA(b1-4)2,5-Anhydro-Man6S-ol', '3,6-Anhydro-L-Gal(a1-3)Gal', 'GlcN(a1-6)Ins1P',
                   'Ara1P4N(b1-4)GlcN(a1-6)GlcN1P(b1-1)Ara4N']:  # open chains, anhydro bridges, inositol and anomeric diesters are numbered from the structure, not the string
        smiles = glycan_to_smiles(glycan)
        for _ in range(5):
            shuffled = Chem.MolToSmiles(Chem.MolFromSmiles(smiles), doRandom = True, canonical = False)
            assert smiles_to_iupac(shuffled) == smiles_to_iupac(smiles), shuffled
    assert smiles_to_iupac(glycan_to_smiles('Gal4Pyr6Pyr(b1-3)Gal(b1-4)Glc')) == 'Gal4Pyr6Pyr(b1-3)Gal(b1-4)Glc'  # the ketal bridging two positions is one pyruvate, not dropped
    for glycan in ['D-Rha4NFo(a1-2)D-Rha4NFo', 'Neu5Ac9NAc(a2-6)Gal', 'D-Apif(b1-2)Glc', 'Oli3NAc(b1-3)Qui', 'QuiNAc4NAc(b1-4)Glc', 'GlcN2Myr3Myr4P(b1-6)GlcN1P2Myr3Myr',
                   'IdoA2S(a1-4)GlcNS6S', 'D-6dAltHep(b1-3)Glc', 'L-4dThrHexA4en(a1-4)GlcNAc', 'Glc(a1-3)1,5-Anhydro-GlcNAc-ol']:  # each comes back in the spelling glycowork uses, not as Per4Fo, Kdn5NAc9NAc, D-Api, OliNAc or BacNAc4Ac
        assert smiles_to_iupac(glycan_to_smiles(glycan)) == glycan
    assert smiles_to_iupac(glycan_to_smiles('GlcA2Pyr3Pyr(b1-4)Glc'), strict = True) == 'GlcA2Pyr3Pyr(b1-4)Glc'


@pytest.mark.parametrize('glycan',
                         ['Gal(b1-1)Rib-ol', '[Glc(b1-2)]Rib5P-ol(1-5)Rib5P-ol', 'Neu5Ac(a2-3)Gal(b1-3)HexNAc-ol',
                          'D-RhaNAc(a1-2)D-RhaNAc', 'GlcN2Myr3Myr4P(b1-6)GlcN1P2Myr3Myr', 'Fuc2F(a1-2)Gal', 'LDIdoHep(a1-4)GalNAc', 'L-6dGulHepf(a1-2)D-3dThrPen',
                          'D-6dAraHexOMe(b1-4)DigOMe', 'Hep3Me6Me(a1-3)Penf', '8eLeg5Ac7Ac(a2-3)Gal', '9dNeu5Ac(a2-3)Gal', 'L-2dThrPen4N(a1-6)Glc', 'Ribf-uronic(b1-4)Glc',
                          'D-3dLyxHep-ulosaric(a2-6)Glc', 'D-7dLyxOct-ulosonic(a2-4)Glc', '6dAll3Me(b1-4)Glc', 'GlcNOMyr(b1-6)GlcN'])
def test_builds_what_used_to_be_refused(glycan):
    Chem = pytest.importorskip('rdkit.Chem')
    assert Chem.MolFromSmiles(glycan_to_smiles(glycan)) is not None


def test_refuses_to_drop_an_alditol_it_cannot_name():
    with pytest.raises(GlycanSMILESError):
        smiles_to_iupac(glycan_to_smiles('Gal(b1-2)Api-ol'))  # a branched chain is no alditol the reader numbers


def test_strict_refuses_to_guess_a_position():
    assert glycan_to_smiles('Gal(b1-?)Glc')
    assert 'NC(=O)' not in glycan_to_smiles('GlcNOMyr') and 'NC(C)=O' not in glycan_to_smiles('GalOAcN')  # an O-prefixed group takes a hydroxyl, never the amine
    with pytest.raises(GlycanSMILESError):
        glycan_to_smiles('Gal(b1-?)Glc', strict = True)
    for glycan, msg in [('9dGlc', 'no position 9 to deoxygenate'), ('L-6dGalOct', 'no pyranose form'), ('1,6-Anhydro-2,5-Anhydro-Glc', 'more than one bridge'),
                        ('GlcA6S(b1-4)Glc', 'not defined on the carboxyl')]:  # residues that have no molecule are refused, never guessed
        with pytest.raises(GlycanSMILESError, match = msg):
            glycan_to_smiles(glycan)


@pytest.mark.parametrize('glycan, settled', [
    ('Gal3/6S(b1-3)GalNAc', 'Gal3S(b1-3)GalNAc'),
    ('Neu5Ac(a2-3)Gal3/6S(b1-4)GlcNAc', 'Neu5Ac(a2-3)Gal6S(b1-4)GlcNAc'),
    ('HexNAc(b1-3/4)Gal3/6S(b1-3)GalNAc', 'HexNAc(b1-3)Gal6S(b1-3)GalNAc'),  # a linkage that may need position 3 gets it
    ('Neu5Ac(a2-3/6)Gal3/6S(b1-3)GalNAc', 'Neu5Ac(a2-6)Gal3S(b1-3)GalNAc'),
    ('GalNAc4S4/6S(b1-4)GlcA', 'GalNAc4S6S(b1-4)GlcA'),
    ('Fuc(a1-3)GalNAc4/6PCho(b1-4)GlcNAc', 'Fuc(a1-3)GalNAc4PCho(b1-4)GlcNAc'),
    ('Gal(b1-4)Glc3/6P-ol', 'Gal(b1-4)Glc3P-ol')])
def test_smiles_of_a_group_with_several_positions(glycan, settled):
    assert glycan_to_smiles(glycan) == glycan_to_smiles(settled)
    assert compare_glycans(settled, glycan)
    with pytest.raises(GlycanSMILESError, match = 'no known position'):
        glycan_to_smiles(glycan, strict = True)


def test_smiles_refuses_a_group_without_an_open_position():
    with pytest.raises(GlycanSMILESError, match = 'no free position'):
        glycan_to_smiles('Neu5Ac(a2-3)[GlcNAc(b1-6)]Gal3/6S(b1-3)GalNAc')  # not a sulfate bridging the galactose and a linkage


def test_molecule_graph_matches_rdkit():
    Chem = pytest.importorskip('rdkit.Chem')
    for glycan, expected in KNOWN:
        molecule = glycan_to_molecule(glycan)
        mol = Chem.MolFromSmiles(molecule.smiles)
        assert [a[0] for a in molecule.atoms] == [a.GetSymbol() for a in mol.GetAtoms()], glycan
        assert {frozenset((f, s)): o for f, s, o in molecule.bonds} == {
            frozenset((b.GetBeginAtomIdx(), b.GetEndAtomIdx())): int(b.GetBondTypeAsDouble()) for b in mol.GetBonds()}, glycan
        mine = {frozenset(frozenset(molecule.bonds[b][:2]) for b in ring) for ring in molecule.rings}
        theirs = {frozenset(frozenset((mol.GetBondWithIdx(b).GetBeginAtomIdx(), mol.GetBondWithIdx(b).GetEndAtomIdx())) for b in r)
                  for r in mol.GetRingInfo().BondRings()}
        assert mine == theirs, glycan


@pytest.mark.parametrize('glycan, smiles', [
    ('Glc2GroA', 'OC1O[C@H](CO)[C@@H](O)[C@H](O)[C@H]1OC(=O)C(O)CO'),  # the glyceryl ester of gellan, not GlcA with a glycerol ether
    ('Glc1GroA', 'OC(=O)C(CO)OC1O[C@H](CO)[C@@H](O)[C@H](O)[C@H]1O'),  # glucosylglycerate, a glycoside
    ('QuiNAc4NGroA', 'OC1O[C@H](C)[C@@H](NC(=O)C(O)CO)[C@H](O)[C@H]1NC(C)=O'),
    ('ManNAc4PGroA', 'OC1O[C@H](CO)[C@@H](OP(=O)(O)OC(CO)C(=O)O)[C@H](O)[C@@H]1NC(C)=O'),
    ('GalNAc3PGroAN', 'OC1O[C@H](CO)[C@H](O)[C@H](OP(=O)(O)OC(CO)C(N)=O)[C@H]1NC(C)=O'),
    ('GlcA1PGroA6N', 'OC(=O)C(O)COP(=O)(O)OC1O[C@H](C(=O)N)[C@@H](O)[C@H](O)[C@H]1O')])
def test_smiles_glyceric_acid(glycan, smiles):
    assert glycan_to_smiles(glycan) == smiles
    assert smiles_to_iupac(smiles) == glycan


def test_smiles_glyceric_acid_is_no_uronic_acid():
    assert glycan_to_smiles('Glc6PGroAc') == glycan_to_smiles('GlcAc6PGro')  # an acetylated PGro
    assert 'C(=O)O' in glycan_to_smiles('GlcAGro')  # the A before a group still oxidizes the sugar
    assert glycan_to_mass('Glc6PGroA') == pytest.approx(348.0458, abs = 0.001)  # raised without a primary alcohol to oxidize
    with pytest.raises(GlycanSMILESError):
        smiles_to_iupac('OCC(O)C(=O)OC1O[C@H](CO)[C@@H](O)[C@H](O)[C@H]1O')  # the anomeric ester is not Glc1GroA


@pytest.mark.parametrize('glycan, smiles', [
    ('GalA6Ala', 'OC1O[C@H](C(=O)NC(C)C(=O)O)[C@H](O)[C@H](O)[C@H]1O'),  # an amide, and no stereocentre on the alanine, as the name states none
    ('GlcA6Ser', 'OC1O[C@H](C(=O)NC(CO)C(=O)O)[C@@H](O)[C@H](O)[C@H]1O'),
    ('GlcA6Thr', 'OC1O[C@H](C(=O)NC(C(C)O)C(=O)O)[C@@H](O)[C@H](O)[C@H]1O'),
    ('GalA4PEtN6Lys', 'OC1O[C@H](C(=O)NC(CCCCN)C(=O)O)[C@H](OP(=O)(O)OCCN)[C@H](O)[C@H]1O'),  # through the alpha-amine
    ('GlcAGlu', 'OC1O[C@H](C(=O)NC(CCC(=O)O)C(=O)O)[C@@H](O)[C@H](O)[C@H]1O'),
    ('GlcA6Gly', 'OC1O[C@H](C(=O)NCC(=O)O)[C@@H](O)[C@H](O)[C@H]1O')])
def test_smiles_amino_acid_amides(glycan, smiles):
    assert glycan_to_smiles(glycan) == smiles
    assert smiles_to_iupac(smiles) == glycan


def test_smiles_amino_acid_positions():
    assert glycan_to_smiles('GalALys(a1-4)GalNAc') == glycan_to_smiles('GalA6Lys(a1-4)GalNAc')  # without a number it still sits on the carboxyl
    assert glycan_to_smiles('GalN2Ala') == glycan_to_smiles('GalNAla')  # on an amine the sugar binds the alanine's carboxyl instead
    assert glycan_to_mass('GalA6Ala') == pytest.approx(265.0798, abs = 0.001)


@pytest.mark.parametrize('glycan', ['GalA6ThrAc', 'GalAAlaLys', 'GlcNAcA3NFoAla6N', 'GlcNAcAla', 'Glc6Thr'])
def test_smiles_amino_acids_are_not_guessed(glycan):  # a group on the amino acid, two groups on one carboxyl, and a sugar without a carboxyl
    with pytest.raises(GlycanSMILESError):
        glycan_to_smiles(glycan)


def test_molecule_graph_is_self_consistent():
    for glycan, expected in KNOWN:
        molecule = glycan_to_molecule(glycan)
        assert len(molecule.atom_monos) == len(molecule.atoms)
        assert len(molecule.bond_monos) == len(molecule.bonds)
        assert all(0 <= f < len(molecule.atoms) and 0 <= s < len(molecule.atoms) for f, s, o in molecule.bonds)
        assert all(0 <= b < len(molecule.bonds) for ring in molecule.rings for b in ring)


# a wildcard residue has no anomeric stereochemistry for the reader to recover
UNREADABLE = ('Hex',)
ROUND_TRIP = [glycan for glycan, expected in KNOWN if not any(piece in glycan for piece in UNREADABLE)]


@pytest.mark.parametrize('glycan', ROUND_TRIP)
def test_round_trip(glycan):
    assert canonicalize_iupac(smiles_to_iupac(glycan_to_smiles(glycan))) == canonicalize_iupac(glycan)


def test_round_trip_keeps_every_residue():
    for glycan in ROUND_TRIP:
        back = smiles_to_iupac(glycan_to_smiles(glycan))
        assert back.count('(') == glycan.count('('), glycan


def test_refuses_to_drop_a_residue_it_cannot_name():
    with pytest.raises(GlycanSMILESError):
        smiles_to_iupac(glycan_to_smiles('Gal(b1-2)Glc-ol').replace('[C@H](O)CO', '[C@](C)(O)CO'))  # a C-branched alditol matches no chain


@pytest.mark.parametrize('text, expected', [
    ('OC1O[C@H](CO)[C@@H](O)[C@H](O)[C@H]1O', True),
    ('Gal(b1-4)Glc', False),
    ('Neu5Ac(a2-3)Gal(b1-4)GlcNAc', False),
    ('Hex5HexNAc4Fuc1', False),
    ('WURCS=2.0/2,2,1/[a2122h-1b_1-5]', False),
    ('', False),
    ('OC1OCCCC1O', True),  # no stereocenter, so it has to be parsed to be recognized
    ('OC1OCCCCO', False),  # ...and an unclosed ring never parses
    ('OCC(O)C(O)C(O)CO', True),  # an open chain without stereocenters
])
def test_looks_like_smiles(text, expected):
    assert looks_like_smiles(text) is expected


def test_parse_smiles_refuses_what_it_cannot_read():
    with pytest.raises(GlycanSMILESError):
        parse_smiles('Gal(b1-4)Glc')
    with pytest.raises(GlycanSMILESError):
        parse_smiles('OC1OCCCC')
    with pytest.raises(GlycanSMILESError, match = 'cannot read atom'):
        parse_smiles('C[foo]')
    from glycowork.motif.smiles import _skeleton, _ring_digit
    with pytest.raises(GlycanSMILESError, match = 'no skeleton'):
        _skeleton('Xyzzy', '')
    with pytest.raises(GlycanSMILESError, match = 'nested too deeply'):
        _ring_digit(100)
    with pytest.raises(GlycanSMILESError, match = 'carboxyl'):  # a sialic acid's C1 is its carboxyl, which takes an ester or an amide but no sulfate
        glycan_to_molecule('Neu5Ac1S(a2-3)Gal')
    with pytest.raises(GlycanSMILESError):  # nothing ring-shaped at all
        smiles_to_iupac('CCCCCCC')
    with pytest.raises(GlycanSMILESError):  # rings that match no monosaccharide
        smiles_to_iupac('OC1OCCCC1O.OC1OCCCC1O')
    with pytest.raises(GlycanSMILESError):  # two glycans in one string
        smiles_to_iupac('OC1OC(CO)C(O)C(O)C1O.OC1OC(CO)C(O)C(O)C1O')
    # a group without a name (a TMS ether, an ether chain too long to walk) is dropped by default and refused when strict
    for group in ['[Si](C)(C)C', 'C' * 70]:
        tagged = f'O[C@@H]1O[C@H](CO{group})[C@@H](O)[C@H](O)[C@H]1O'
        assert smiles_to_iupac(tagged) == 'Glc'
        with pytest.raises(GlycanSMILESError, match = 'unrecognized substituent'):
            smiles_to_iupac(tagged, strict = True)


def test_constrain_prot():
    # Test replacing non-library characters with 'z'
    proteins = ['ABC', 'XYZ', 'A1C']
    chars = {'A': 1, 'B': 2, 'C': 3}
    result = constrain_prot(proteins, chars)
    assert result == ['ABC', 'zzz', 'AzC']
    result = constrain_prot(proteins)
    assert result == ['ABC', 'XYZ', 'AzC']


def test_prot_to_coded():
    proteins = ['ABC', 'DE']
    chars = {'A': 0, 'B': 1, 'C': 2, 'D': 3, 'E': 4, 'z': 5}
    pad_len = 5
    result = prot_to_coded(proteins, chars, pad_len)
    # ABC should be [0,1,2,5,5] where len(chars)-1 is padding
    # DE should be [3,4,5,5,5]
    assert result[0] == [0, 1, 2, 5, 5]
    assert result[1] == [3, 4, 5, 5, 5]
    result = prot_to_coded(proteins)
    assert len(result[0]) == 1000


def test_string_to_labels():
    chars = {'A': 1, 'B': 2, 'C': 3}
    assert string_to_labels('ABC', chars) == [1, 2, 3]
    assert string_to_labels('BAC', chars) == [2, 1, 3]
    assert string_to_labels('', chars) == []
    assert len(string_to_labels('ABC')) == 3


def test_pad_sequence():
    seq = [1, 2, 3]
    max_length = 5
    pad_label = 0
    result = pad_sequence(seq, max_length, pad_label)
    assert result == [1, 2, 3, 0, 0]
    result = pad_sequence(seq, max_length)
    # Test when sequence is longer than max_length
    seq = [1, 2, 3, 4, 5, 6]
    max_length = 4
    result = pad_sequence(seq, max_length, pad_label)
    assert result == [1, 2, 3, 4, 5, 6]  # Should not truncate


def test_get_core():
    assert get_core('Neu5Ac') == 'Neu5Ac'
    assert get_core('GlcNAc') == 'GlcNAc'
    assert get_core('Gal6S') == 'Gal'
    assert get_core('Man3S') == 'Man'
    assert get_core('6dAlt') == '6dAlt'


def test_get_modification():
    assert get_modification('Neu5Ac9Ac') == '9Ac'
    assert get_modification('GlcNAc') == ''
    assert get_modification('Gal6S') == '6S'
    assert get_modification('Man3S') == '3S'
    assert get_modification('Gal3S6S') == '3S6S'


def test_get_core_expands_position_lists():
    # Neu5,9Ac2 is Neu5Ac9Ac with its positions listed once, so core and modification come out the same
    assert get_core('Neu5,9Ac2') == get_core('Neu5Ac9Ac') == 'Neu5Ac'
    assert get_modification('Neu5,9Ac2') == get_modification('Neu5Ac9Ac') == '9Ac'
    assert get_modification('Neu5,7,9Ac3') == '7Ac9Ac' and get_modification('Neu4,5Ac2') == '4Ac'
    assert get_core('Gal3,6S2') == 'Gal' and get_modification('Gal3,6S2') == '3S6S'


def test_get_stem_lib():
    lib = {'Neu5Ac': 1, 'Gal6S': 2, 'GlcNAc': 3, 'Neu5Gc8S': 4}
    result = get_stem_lib(lib)
    assert result == {'Neu5Ac': 'Neu5Ac', 'Gal6S': 'Gal', 'GlcNAc': 'GlcNAc', 'Neu5Gc8S': 'Neu5Gc'}


def test_stemify_glycan():
    # Test basic glycan
    result = stemify_glycan("Neu5Ac9Ac(a2-3)Gal(b1-4)GlcNAc")
    assert result == "Neu5Ac(a2-3)Gal(b1-4)GlcNAc"
    result = stemify_glycan("Neu5Ac9Ac")
    assert result == "Neu5Ac"
    # Test glycan with multiple modifications
    result = stemify_glycan("Neu5Ac9Ac(a2-3)Gal6S(b1-4)GlcNAc")
    assert result == "Neu5Ac(a2-3)Gal(b1-4)GlcNAc"
    assert stemify_glycan("Neu5Ac9Ac(a2-3)Gal6S(b1-4)GlcNAc6S") == "Neu5Ac(a2-3)Gal(b1-4)GlcNAc"
    assert stemify_glycan("Neu5Ac9Ac(a2-3)Gal(b1-4)GlcNAc", stem_lib = {}) == "Neu5Ac9Ac(a2-3)Gal(b1-4)GlcNAc"  # nothing to stem with, so the glycan comes back as given


def test_glycan_to_composition():
    # Test basic glycan
    result = glycan_to_composition("Neu5Ac(a2-3)Gal(b1-4)GlcNAc")
    assert result == {'Neu5Ac': 1, 'Hex': 1, 'HexNAc': 1}
    # A composition passed by mistake says so, instead of "expected string or bytes-like object, got 'dict'" or only blaming the spelling
    with pytest.raises(TypeError, match = 'composition dict already is one'):
        glycan_to_composition({'Hex': 5, 'HexNAc': 4})
    with pytest.raises(ValueError, match = "'H5N4' is a composition"):
        glycan_to_composition('H5N4')
    #result = glycan_to_composition('Neu5Ac(a2-3/6)Gal(b1-3)GalNAc')
    # Test glycan with sulfation
    result = glycan_to_composition("Neu5Ac(a2-3)Gal6S(b1-4)GlcNAc")
    assert result == {'Neu5Ac': 1, 'Hex': 1, 'HexNAc': 1, 'S': 1}
    # canonicalize_iupac sorts an aglycone among the residue's modifications (GalNAc6S1Thr to GalNAc1Thr6S)
    assert glycan_to_composition(canonicalize_iupac("Gal(b1-3)GalNAc6S1Thr")) == glycan_to_composition("Gal(b1-3)GalNAc6S1Thr") == {'Hex': 1, 'HexNAc': 1, 'S': 1}
    assert glycan_to_composition("Gal(a1-2)Gal(b1-4)Glc1Cer6Aep") == {}  # a lib residue keeps its aglycone, and its Aep has no composition key
    # Test lactonization
    result = glycan_to_composition("Neu1,7lactone5,9Ac2(a2-3)Gal(b1-4)Glc")
    assert result == {'Neu5Ac': 1, 'Hex': 2, '-H2O': 1, 'Ac': 1}
    # a residue that is its core minus water (a lyase's unsaturated uronic acid, an anhydro sugar) counts as the core plus '-H2O'; one whose core glycowork does not know keeps an empty composition
    assert glycan_to_composition("L-4dThrHexA4en(?1-4)Rha3S") == {'HexA': 1, 'dHex': 1, 'S': 1, '-H2O': 1}
    # a sialic acid lib lacks has the composition of its core and its counted substituents, and the mass glycan_to_mass gives it
    assert glycan_to_composition('Neu5Gc7Ac8Ac9Ac(a2-6)GalNAc') == {'HexNAc': 1, 'Neu5Gc': 1, 'Ac': 3} and glycan_to_composition('Neu1Me5Gc(a2-6)GalNAc') == {'HexNAc': 1, 'Neu5Gc': 1, 'Me': 1}
    assert abs(composition_to_mass(glycan_to_composition('Neu5Gc7Ac8Ac9Ac(a2-6)GalNAc')) - glycan_to_mass('Neu5Gc7Ac8Ac9Ac(a2-6)GalNAc')) < 1e-6
    # substituents written as a position list count one each
    assert glycan_to_composition('Gal3,4S2(b1-4)Glc') == glycan_to_composition('Gal3S4S(b1-4)Glc') == {'Hex': 2, 'S': 2} and glycan_to_composition('Glc2,3,4Ac3(b1-4)Glc') == {'Hex': 2, 'Ac': 3}
    assert glycan_to_mass('GalNAc4,6S2(b1-4)GlcA') == glycan_to_mass('GalNAc4S6S(b1-4)GlcA')
    assert glycan_to_composition(canonicalize_iupac('D2S6')) == {'HexA': 1, 'HexN': 1, 'S': 3, '-H2O': 1}
    assert glycan_to_composition("3,6-Anhydro-Gal2S(a1-3)Gal4S") == {'Hex': 2, 'S': 2, '-H2O': 1}
    assert round(glycan_to_mass("3,6-Anhydro-Gal(a1-3)Gal4S"), 4) == 404.0625
    assert glycan_to_composition("L-4dThrHexA4en6N(a1-4)GlcNAc") == {}
    # a residue lib lacks whose substituents are all counted has the composition of its core plus them, and an anhydro one that minus water: the 2,5-anhydrotalitol that deaminative cleavage leaves of a GalNAc (GlycoPOST GPST000068's fucosylated chondroitin sulfates)
    assert glycan_to_composition("Gal(b1-4)3,6-Anhydro-L-Gal2Me(a1-3)Gal") == {'Hex': 3, 'Me': 1, '-H2O': 1}
    assert glycan_to_composition('GalNAc3S4S6S') == {'HexNAc': 1, 'S': 3} and glycan_to_composition('Tal(a1-3)Gal') == {'Hex': 2}
    fcs = 'Fuc2S4S(a1-3)GlcA(b1-3)GalNAc4S6S(b1-4)[Fuc2S4S(a1-3)]GlcA(b1-3)2,5-Anhydro-Tal4S6S-ol'
    assert glycan_to_composition(fcs) == {'Hex': 1, 'HexA': 2, 'HexNAc': 1, 'dHex': 2, 'S': 8, '-H2O': 1}
    assert abs(composition_to_mass(glycan_to_composition(fcs), modification = 'reduced') - glycan_to_mass(fcs)) < 1e-6
    result = glycan_to_composition("{Fuc(a1-2/3)}{HexNAc4/6S(b1-4/6)}Gal(b1-4)GlcNAc(b1-2)Man(a1-3/6)[GlcNAc(b1-2)Man(a1-3/6)]Man(b1-4)GlcNAc(b1-4)[Fuc(a1-6)]GlcNAc")
    assert result == {'Hex': 4, 'HexNAc': 5, 'dHex': 2, 'S': 1}
    # An anchored bit carries more information than the merged form but exactly the same atoms
    assert glycan_to_composition(
        "{Gal(b1-4)[Fuc^(a1-3)]GlcNAc|GlcNAc(b1-4)[Fuc^(a1-6)]GlcNAc}Gal(b1-4)GlcNAc(b1-2)Man(a1-3)[Man(a1-6)]Man(b1-4)GlcNAc(b1-4)GlcNAc") == glycan_to_composition(
        "{Fuc(a1-3/6)}Gal(b1-4)GlcNAc(b1-2)Man(a1-3)[Man(a1-6)]Man(b1-4)GlcNAc(b1-4)GlcNAc")
    # linkages that canonicalize_iupac writes but lib lacks (an open anomer on a 2-linked or 1-1-linked residue) are still linkages
    assert glycan_to_composition("[Gal(a1-4)]GalNAc(a1-3)GalNAc(?1-1)RibOP-ol") == {'Hex': 1, 'HexNAc': 2, 'Pen': 1,
                                                                                    'P': 1}
    assert glycan_to_composition("Kdo(?2-4)[LDManHep(a1-5)]Kdo") == {}
    # a floating substituent, as canonicalize_iupac writes it for S+NeuAc..., counts but is no residue
    assert glycan_to_composition("{OS}Gal(b1-3)[Neu5Ac(a2-6)]GlcNAc(b1-3)Gal(b1-4)Glc-ol") == {'Hex': 3, 'HexNAc': 1,
                                                                                               'Neu5Ac': 1, 'S': 1}
    assert glycan_to_composition("{6S}{Neu5Ac(a2-3)}Gal(b1-4)GlcNAc(b1-6)[Gal(b1-3)]GalNAc") == {'Hex': 2, 'HexNAc': 2,
                                                                                                 'Neu5Ac': 1, 'S': 1}
    # a substituent no composition key covers makes the composition unknown rather than silently dropped (Gal4Pyr6Pyr is no Hex, Rha4N no dHex)
    for g in ("Gal4Pyr6Pyr(b1-4)Glc", "D-Rha4N(a1-2)D-Rha4N", "GalNAc6Aep(b1-4)Glc", "GlcNAcA(b1-4)Glc",
              "Glc(b1-4)Glc1Pam"):
        assert glycan_to_composition(g) == {}
    assert glycan_to_composition("Rhaf(a1-3)Gal1Cer3S") == {'dHex': 1, 'Hex': 1, 'S': 1}
    # a modified residue lib lacks has its core's composition where every substituent is counted (concatenated phosphorylcholine antennae of insect N-glycans); an uncounted one still raises
    assert glycan_to_composition("HexNAc6PCho(?1-?)GlcA(?1-?)Fuc(a1-3)GlcNAc6PCho(b1-2)Man(a1-3)[Man(a1-6)]Man(b1-4)GlcNAc(b1-4)[Fuc(a1-6)]GlcNAc") == {'Hex': 3, 'HexNAc': 4, 'dHex': 2, 'HexA': 1, 'PCho': 2}
    assert glycan_to_composition("HexNAc6S(b1-4)GlcNAc") == {'HexNAc': 2, 'S': 1}
    assert glycan_to_composition("Hex6P(a1-2)Man") == {'Hex': 2, 'P': 1}
    with pytest.raises(ValueError, match = 'Cannot map'):
        glycan_to_composition("HexNAc6Xyz(b1-4)GlcNAc")
    # counted by linkage, as a linkage-specific sialic acid derivatization tells a2-6 from the lactone-forming a2-3/8/9; an unknown one stays Neu5Ac
    assert glycan_to_composition("Neu5Ac(a2-3)Gal(b1-3)[Neu5Ac(a2-6)]GalNAc", sialic_linkage = True) == {'Hex': 1, 'HexNAc': 1, 'Neu5Ac_a2-3': 1, 'Neu5Ac_a2-6': 1}
    assert glycan_to_composition("Neu5Ac(a2-8)Neu5Gc(a2-3/6)Gal(b1-4)Glc", sialic_linkage = True) == {'Hex': 2, 'Neu5Ac_a2-3': 1, 'Neu5Gc': 1}
    assert glycan_to_composition("Neu5Ac9Ac(a2-6)Gal(b1-4)Glc", sialic_linkage = True) == {'Hex': 2, 'Neu5Ac_a2-6': 1, 'Ac': 1}
    # a sialic acid already lactonized (Neu1,7lactone5Ac) reacts no further, so it keeps its key beside its -H2O
    assert glycan_to_composition("Neu1,7lactone5Ac(a2-8)Neu5Ac(a2-3)Gal(b1-4)Glc", sialic_linkage = True) == {'Hex': 2, 'Neu5Ac': 1, '-H2O': 1, 'Neu5Ac_a2-3': 1}


def test_glycan_to_mass():
    # a linkage-specific sialic acid derivatization adds its a2-6 product (ethyl ester, +C2H4) and its lactone (-H2O) to disialyl T
    dst = "Neu5Ac(a2-3)Gal(b1-3)[Neu5Ac(a2-6)]GalNAc"
    assert abs(glycan_to_mass(dst, sialic_derivatization = 'EE') - glycan_to_mass(dst) - 28.0313 + 18.0106) < 1e-3
    assert abs(glycan_to_mass(dst, sialic_derivatization = 'SALSA') - glycan_to_mass(dst) - 41.0629 - 13.0316) < 1e-3
    assert abs(glycan_to_mass(dst, sialic_derivatization = 'EEA') - composition_to_mass('H1N1E1L1', sialic_derivatization = 'EEA')) < 1e-6
    assert abs(glycan_to_mass("GlcA(b1-3)Gal(b1-4)Glc", sialic_derivatization = 'DMA') - glycan_to_mass("GlcA(b1-3)Gal(b1-4)Glc") - 27.0473) < 1e-3  # a uronic acid takes the a2-6 product
    with pytest.raises(ValueError, match = 'unknown'):
        glycan_to_mass("Neu5Ac(a2-3/6)Gal(b1-4)Glc", sialic_derivatization = 'EE')
    with pytest.raises(ValueError, match = 'lactone'):
        glycan_to_mass(dst, sample_prep = 'permethylated', sialic_derivatization = 'EE')
    # a residue outside lib is weighed from its molecule: the ethyl ester of Neu5Ac written out is EE's a2-6 product
    sialyl = "Neu5Ac(a2-6)Gal(b1-4)Glc"
    assert abs(glycan_to_mass("Neu1Et5Ac(a2-6)Gal(b1-4)Glc") - glycan_to_mass(sialyl, sialic_derivatization = 'EE')) < 1e-6
    assert abs(glycan_to_mass("Neu1Et5Ac(a2-6)Gal(b1-4)Glc", sample_prep = 'permethylated') - glycan_to_mass(sialyl, sample_prep = 'permethylated') - 14.0157) < 1e-3  # an ethyl ester instead of the methyl ester
    assert get_formula("Neu1Et5Ac(a2-6)Gal(b1-4)Glc") == get_formula(sialyl, sialic_derivatization = 'EE')
    # serinol's amide is no free carboxyl, with or without its position
    for amide in ['GlcAGroN(b1-4)Glc', 'GlcA6GroN(b1-4)Glc', 'GalAOAcGroN(b1-3)Glc']:
        assert glycan_to_mass(amide, sialic_derivatization = 'EE') == glycan_to_mass(amide)
        assert get_formula(amide, sialic_derivatization = 'EE') == get_formula(amide)
    assert abs(glycan_to_mass('GlcA(b1-4)Glc', sialic_derivatization = 'EE') - glycan_to_mass('GlcA(b1-4)Glc') - 28.0313) < 1e-3
    with pytest.raises(ValueError, match = 'Cannot map'):  # a misspelled residue keeps its spelling hint
        glycan_to_mass("Gal(b1-4)Glx")
    # amidated before permethylation, every sialic acid ends as a dimethylamide, 13.0316 over its methyl ester; one product for both needs no linkage
    assert abs(glycan_to_mass(dst, sample_prep = 'permethylated', sialic_derivatization = ('amide', 'amide')) - glycan_to_mass(dst, sample_prep = 'permethylated') - 2 * 13.0316) < 1e-3
    assert glycan_to_mass("Neu5Ac(a2-?)Gal(b1-4)Glc", sample_prep = 'permethylated', sialic_derivatization = ('amide', 'amide')) == glycan_to_mass(
        "Neu5Ac(a2-3)Gal(b1-4)Glc", sample_prep = 'permethylated', sialic_derivatization = ('dimethylamide', 'dimethylamide'))
    assert get_formula("Neu5Ac(a2-?)Gal(b1-4)Glc", sample_prep = 'permethylated', sialic_derivatization = ('amide', 'amide')) == 'C37H68N2O18'
    assert abs(glycan_to_mass("Neu1,7lactone5,9Ac2(a2-3)Gal(b1-4)Glc") - 657.2115545999999) < 0.1
    assert abs(glycan_to_mass("Neu5Az(a2-3)Gal(b1-4)Glc") - 674.2129516) < 0.1
    assert abs(glycan_to_mass("Neu5Ac(a2-3)Gal(b1-4)Glc") - 633.2115546) < 0.1
    assert abs(glycan_to_mass("Neu5Az9Ac(a2-3)Gal(b1-4)Glc") - 716.2235166) < 0.1
    # metabolic chemical reporter residues are composition keys of their own, so a sequence's composition matches a composition from the instrument
    assert glycan_to_composition("GlcNAz(b1-4)GlcNAz") == {'HexNAz': 2}
    assert glycan_to_composition("Neu5Az9Ac(a2-6)Gal(b1-4)GlcNGly6S") == {'Hex': 1, 'S': 1, 'Ac': 1, 'Neu5Az': 1, 'HexNGly': 1}
    assert glycan_to_composition("Neu5Gly(a2-3)Gal(b1-3)GalNAz1Ser", sialic_linkage = True) == {'Hex': 1, 'Neu5Gly': 1, 'HexNAz': 1}
    assert glycan_to_composition("Neu5Ac8Ac(a2-8)Neu5Ac") == {'Neu5Ac': 2, 'Ac': 1}
    assert abs(glycan_to_mass("Neu5Ac(a2-3)Gal(b1-4)Glc", adduct = "C2H4O2") - 693.2325546) < 0.1
    assert abs(glycan_to_mass("Neu5Ac(a2-3)Gal(b1-4)Glc", adduct = "-C2H4O2") - 573.1905546) < 0.1
    assert abs(glycan_to_mass("GalOS(b1-3)GalNAc4/6S") - 543.0563546) < 0.1
    assert abs(glycan_to_mass("Neu5Ac9Ac(a2-3)Gal(b1-4)Glc") - 675.2220546) < 0.1
    assert abs(glycan_to_mass("Neu4Ac5Ac9Ac(a2-3)Gal(b1-4)Glc") - 717.2325546) < 0.1
    assert abs(glycan_to_mass(
        "{Gal(b1-4)[Fuc^(a1-3)]GlcNAc|GlcNAc(b1-4)[Fuc^(a1-6)]GlcNAc}Gal(b1-4)GlcNAc(b1-2)Man(a1-3)[Man(a1-6)]Man(b1-4)GlcNAc(b1-4)GlcNAc") - 1421.5179) < 0.1
    # Kdo is outside the composition vocabulary, so it is weighed from its molecule: C16H26O15, 10 groups permethylated (8 OH, 2 COOH), 8 peracetylated (alcohols only)
    assert abs(glycan_to_mass("Kdo(a2-4)Kdo") - 458.1272) < 0.001
    assert abs(glycan_to_mass("Kdo(a2-4)Kdo", sample_prep = 'permethylated') - 598.2837) < 0.001
    assert abs(glycan_to_mass("Kdo(a2-4)Kdo", sample_prep = 'peracetylated') - 794.2117) < 0.001
    with pytest.raises(ValueError, match = 'No valid composition'):  # neither a composition nor a defined structure, so there is no mass to report
        glycan_to_mass("Kdo(a2-?)Monosaccharide")
    # a dehydration removes hydroxyls derivatization would cap: 3,6-anhydro-Gal keeps two of its four (6 caps on Gal-AnGal), a 4,5-unsaturated uronic acid two OH and its carboxyl
    assert abs(glycan_to_mass("Gal(b1-4)3,6-Anhydro-Gal", sample_prep = 'permethylated') - 408.1996) < 0.001
    assert get_formula("Gal(b1-4)3,6-Anhydro-Gal", sample_prep = 'permethylated') == 'C18H32O10'
    assert abs(glycan_to_mass("Gal(b1-4)3,6-Anhydro-Gal", sample_prep = 'peracetylated') - 576.1690) < 0.001
    assert abs(glycan_to_mass("D-4dThrHexA4en(b1-3)GalNAc", sample_prep = 'permethylated') - 477.2210) < 0.001
    assert abs(glycan_to_mass("Gal(a1-3)2,5-Anhydro-D-Alt-ol", sample_prep = 'permethylated') - 424.2309) < 0.001
    # an alditol is reduced already: lactitol is C12H24O11, 344.1319, and permethylated it carries 9 methyls
    assert abs(glycan_to_mass("Gal(b1-4)Glc-ol") - 344.1319) < 0.001
    assert glycan_to_mass("Gal(b1-4)Glc-ol") == glycan_to_mass("Gal(b1-4)Glc", modification = 'reduced') == glycan_to_mass("Gal(b1-4)Glc-ol", modification = 'reduced')
    assert abs(glycan_to_mass("Gal(b1-4)Glc-ol", sample_prep = 'permethylated') - 470.2727) < 0.001
    assert abs(glycan_to_mass("[GlcNAc(b1-4)]Rib5P-ol(1-5)Rib5P-ol") - 649.1385) < 0.001  # an alditol inside the chain is one as well
    # inositol has no ring oxygen, so it has one OH more to derivatize than the Hex its composition counts
    assert abs(glycan_to_mass("Man(a1-3)Man(a1-2)Ins", sample_prep = 'permethylated') - 672.3568) < 0.001
    assert glycan_to_mass("Man(a1-3)Man(a1-2)Ins") == glycan_to_mass("Man(a1-3)Man(a1-2)Glc")
    # deuteropermethylation (CD3I) puts CD3 where permethylation puts CH3, D3-H3 heavier per methyl on every path: 9 methyls on lactitol, 10 on Kdo2 (from the molecule), 12 on Man2Ins
    for glycan, methyls in [("Gal(b1-4)Glc-ol", 9), ("Kdo(a2-4)Kdo", 10), ("Man(a1-3)Man(a1-2)Ins", 12)]:
        assert abs(glycan_to_mass(glycan, sample_prep = 'deuteropermethylated') - glycan_to_mass(glycan, sample_prep = 'permethylated') - methyls * 3.018831) < 1e-6
    # peracetylation spares acids and acetylates N-methylamines, so pyrophosphates, phosphodiesters, methyl esters and N-methyls are weighed from the molecule
    assert abs(glycan_to_mass("Man(b1-4)GlcNAc(b1-4)GlcNAc1PP", sample_prep = 'peracetylated') - 1082.2393) < 0.001
    assert abs(glycan_to_mass("Gal(b1-2)GlcA6Me", sample_prep = 'peracetylated') - 664.1851) < 0.001
    with pytest.raises(ValueError, match = 'Cannot map'):  # a misspelled residue has neither a composition nor a molecule to count
        get_formula('Man6P(a1-?)Hexx', sample_prep = 'peracetylated')
    # permethylation turns phosphoethanolamine into phosphocholine
    assert glycan_to_mass("Glc6PEtN", sample_prep = 'permethylated') == glycan_to_mass("Glc6PCho", sample_prep = 'permethylated')
    # and a free amine into a trimethylammonium, weighed as that cation minus H: Gal(b1-4)GlcN takes 10 methyls (4 on Gal, 3 on GlcN's OH, 3 on its N), GlcN 7, the glycyl amine of GlcNGly 3 of its 8;
    # an N-sulfate (GlcNS) leaves one N-H (5 methyls), while GlcN6S keeps a free amine (6); peracetylation acetylates the amine once (8 acetyls on Gal(b1-4)GlcN)
    assert get_formula("Gal(b1-4)GlcN", sample_prep = 'permethylated') == get_formula({'Hex': 1, 'HexN': 1}, sample_prep = 'permethylated') == 'C22H43NO10'
    assert abs(glycan_to_mass("Gal(b1-4)GlcN", sample_prep = 'permethylated') - calculate_adduct_mass('C22H43NO10')) < 1e-5
    assert abs(composition_to_mass({'Hex': 1, 'HexN': 1}, sample_prep = 'permethylated') - calculate_adduct_mass('C22H43NO10')) < 1e-5
    assert get_formula("GlcN", sample_prep = 'permethylated') == 'C13H27NO5' and get_formula("GlcNGly", sample_prep = 'permethylated') == 'C16H32N2O6'
    assert get_formula("GlcNS", sample_prep = 'permethylated') == get_formula({'HexN': 1, 'S': 1}, sample_prep = 'permethylated') == 'C11H23NO8S'
    assert get_formula("GlcN6S", sample_prep = 'permethylated') == 'C12H25NO8S'
    assert abs(glycan_to_mass("GlcN6S", sample_prep = 'permethylated') - calculate_adduct_mass('C12H25NO8S')) < 1e-5
    assert get_formula("Gal(b1-4)GlcN", sample_prep = 'peracetylated') == 'C28H39NO18' and get_formula("Gal(b1-4)GlcN") == 'C12H23NO10'
    assert round((glycan_to_mass("GlcN", sample_prep = 'deuteropermethylated') - glycan_to_mass("GlcN", sample_prep = 'permethylated')) / calculate_adduct_mass('D3-H3')) == 7
    # deuteroperacetylated, every acetyl added is a CD3CO; peracetylation acetylates the nitrogen of an N-sulfated hexosamine, while an O-sulfate keeps its hydroxyl
    for glycan, acetyls in (('Gal(b1-4)GlcNAc', 7), ('GlcNS(a1-4)GlcA', 7), ('GlcN6S(a1-4)GlcA', 6), ('GlcNS6S(a1-4)IdoA2S(a1-4)GlcNS', 8)):
        assert round((glycan_to_mass(glycan, sample_prep = 'peracetylated') - glycan_to_mass(glycan)) / calculate_adduct_mass('C2H2O')) == acetyls
        assert abs(glycan_to_mass(glycan, sample_prep = 'deuteroperacetylated') - glycan_to_mass(glycan, sample_prep = 'peracetylated') - acetyls * calculate_adduct_mass('D3-H3')) < 1e-6
        assert abs(calculate_adduct_mass(get_formula(glycan, sample_prep = 'deuteroperacetylated')) - glycan_to_mass(glycan, sample_prep = 'deuteroperacetylated')) < 1e-5
    assert get_formula('GlcNS(a1-4)GlcA', sample_prep = 'deuteroperacetylated') == get_formula('HexN1HexA1S1', sample_prep = 'deuteroperacetylated') == 'C26H14D21NO21S'
    assert abs(composition_to_mass('HexN2HexA2S2', sample_prep = 'deuteroperacetylated') - 1392.4787) < 1e-3 and abs(composition_to_mass('H5N4', sample_prep = 'deuteroperacetylated', modification = 'reduced') - 2813.3721) < 1e-3
    assert get_formula({}, sample_prep = 'deuteropermethylated') == 'C2D6O' and get_formula({}, sample_prep = 'deuteroperacetylated') == 'C4D6O3'
    # a composition, as a dict or in any string format canonicalize_composition reads, is weighed by composition_to_mass
    assert glycan_to_mass({'Hex': 5, 'HexNAc': 4}) == glycan_to_mass('H5N4') == glycan_to_mass('HexNAc(4)Hex(5)') == composition_to_mass('H5N4')
    assert glycan_to_mass('H5N4F1', sample_prep = 'permethylated', modification = 'reduced') == composition_to_mass('H5N4F1', sample_prep = 'permethylated', modification = 'reduced')
    assert glycan_to_mass('H5N4F1', sample_prep = 'deuteropermethylated', modification = 'reduced_D') == composition_to_mass('H5N4F1', sample_prep = 'deuteropermethylated', modification = 'reduced_D')
    assert glycan_to_mass('H5N4F1', peptide = 'EEQYNSTYR') == composition_to_mass('H5N4F1', peptide = 'EEQYNSTYR')
    # NaBD4 puts one D where the alditol molecule has an H, also where the glycan is weighed atom by atom (a heptose, a peracetylated phosphate)
    for sp in ['underivatized', 'peracetylated', 'permethylated']:
        for g in ['Glc(a1-3)LDManHep-ol', 'Glc6P(a1-4)Glc-ol', 'Gal(b1-4)Glc-ol']:
            assert np.isclose(glycan_to_mass(g, sample_prep = sp, modification = 'reduced_D') - glycan_to_mass(g, sample_prep = sp), 1.006277)
            assert np.isclose(calculate_adduct_mass(get_formula(g, sample_prep = sp, modification = 'reduced_D')), glycan_to_mass(g, sample_prep = sp, modification = 'reduced_D'))
    assert get_formula('Glc(a1-3)LDManHep-ol', modification = 'reduced_D') == 'C13H25DO12'
    # an alditol has no reducing end left to carry a label, in any sample preparation
    for func in [glycan_to_mass, get_formula]:
        for sp in ['underivatized', 'deuteropermethylated']:
            for label in ['2AB', 'PA', 'benzyl']:
                with pytest.raises(ValueError, match = 'no free reducing end'):
                    func('Gal(b1-4)Glc-ol', sample_prep = sp, modification = label)
    assert np.isclose(glycan_to_mass('Rib-ol(5-3)Gal', modification = '2AB') - glycan_to_mass('Rib-ol(5-3)Gal'), 120.0687)  # an alditol inside the chain leaves the reducing end free
    # neither does an aldonic acid, inositol, an anomeric aglycone, or a residue linked through its anomeric carbon have a reducing end, for reduction as for a label
    for g in ['Gal(b1-4)Glc-onic', 'Man(a1-2)Ins', 'Gal(b1-3)GalNAc1Ser', 'Gal(b1-4)Glc1Cer', 'Gal(b1-4)Glc1Me', 'Glc(a1-3)Glc1P', 'Kdo(a2-4)Kdo2Me', 'Gal(b1-4)Glc1Bn', 'Glc(a1-2)Fru', 'Glc(a1-1)Glc',
              'Fru(b2-1)Glc', 'Gal(a1-6)Glc(a1-2)Fru', 'Glc(a1-2)[Gal(a1-6)]Fru', 'Rib-ol(5-1)Gal', '{Fuc(a1-?)}Glc(a1-1)Glc']:
        for func in [glycan_to_mass, get_formula]:
            for mod in ['reduced', '2AB']:
                with pytest.raises(ValueError, match = 'no free reducing end'):
                    func(g, modification = mod)
    # a substituent or linkage elsewhere, a ketose's C1, an undefined linkage, or a bridge away from the anomeric carbon leaves it free
    for g in ['Gal(b1-4)Glc6Me', 'Gal6S(b1-4)GlcNAc', 'Gal(b1-4)GlcA', 'Kdo(a2-4)Kdo', 'Gal(b1-3)Fru1P', 'GlcA(b1-4)2,5-Anhydro-Man', 'Fuc(a1-2)[Gal(a1-3)]Glc', 'Gal(b1-?)Glc', 'Fruf(b2-1)Fruf']:
        assert np.isclose(glycan_to_mass(g, modification = '2AB') - glycan_to_mass(g), 120.0687), g
    assert abs(glycan_to_mass('Fuc(a1-3)GlcNAc', modification = 'reduced') - 369.1635) < 0.001 and get_formula('Fuc(a1-3)GlcNAc', modification = 'reduced') == 'C14H27NO10'
    assert np.isclose(calculate_adduct_mass(get_formula('Gal(b1-4)Glc6Me', modification = '2AB')), glycan_to_mass('Gal(b1-4)Glc6Me', modification = '2AB'))
    # an adduct formula counts every atom with the sign of its part, as its mass does
    for a in ['CH3COOH', 'C2H4O2-H']:
        assert np.isclose(calculate_adduct_mass(get_formula('H5N4', adduct = a)) - calculate_adduct_mass(get_formula('H5N4')), composition_to_mass('H5N4', adduct = a) - composition_to_mass('H5N4'))


def test_calculate_adduct_mass():
    # Test simple molecules
    assert abs(calculate_adduct_mass('H2O') - 18.0106) < 0.001
    assert abs(calculate_adduct_mass('+H2O') - 18.0106) < 0.001
    assert abs(calculate_adduct_mass('CH3COOH') - 60.0211) < 0.001
    assert abs(calculate_adduct_mass('-H2O') + 18.0106) < 0.001
    assert abs(calculate_adduct_mass('C5H6N2-O') - 78.0582) < 0.001  # signed parts, as a net change that loses atoms
    assert abs(calculate_adduct_mass('HD') - 3.021927) < 1e-6  # deuterium is an element: NaBD4 reduction adds H and D
    assert abs(calculate_adduct_mass('D3-H3') - 3.018831) < 1e-6 and abs(calculate_adduct_mass('D3-H3', mass_value = 'average') - 3.018486) < 1e-6  # a CD3 cap over a CH3 one; the reagent's D is isotope-pure, so its average mass is its monoisotopic one
    # Test with different mass types
    h2o_mono = calculate_adduct_mass('H2O', mass_value='monoisotopic')
    h2o_avg = calculate_adduct_mass('H2O', mass_value='average')
    assert h2o_mono != h2o_avg
    # Test enforce_sign
    assert calculate_adduct_mass('CH3COOH', enforce_sign=True) < 0.001
    with pytest.raises(ValueError):
        calculate_adduct_mass('c2h4o2')
    with pytest.raises(ValueError, match = 'not element symbols'):  # well-formed, but Zz is no element
        calculate_adduct_mass('Zz2')


def test_structure_to_basic():
    # Basic glycan
    result = structure_to_basic("Neu5Ac(a2-3)Gal(b1-4)GlcNAc")
    assert result == "Neu5Ac(?1-?)Hex(?1-?)HexNAc"
    result = structure_to_basic("GlcNAc")
    assert result == "HexNAc"
    # Glycan with sulfation
    result = structure_to_basic("Gal6S(b1-4)GlcNAc")
    assert result == "HexOS(?1-?)HexNAc"
    # Glycan with branch
    result = structure_to_basic("Neu5Ac(a2-3)Gal(b1-4)[Fuc(a1-3)]GlcNAc")
    assert result == "Neu5Ac(?1-?)Hex(?1-?)[dHex(?1-?)]HexNAc"
    # An anchor that still names specific monosaccharides could no longer resolve against the mapped backbone
    result = structure_to_basic("{Gal(b1-4)[Fuc^(a1-3)]GlcNAc|GlcNAc(b1-4)[Fuc^(a1-6)]GlcNAc}Gal(b1-4)GlcNAc")
    assert result.startswith("{dHex^(a1-3)[Hex(?1-?)]HexNAc|dHex^(a1-6)[HexNAc(?1-?)]HexNAc}")


def test_map_to_basic():
    assert map_to_basic("Gal") == "Hex"
    assert map_to_basic("Man") == "Hex"
    assert map_to_basic("Glc") == "Hex"
    assert map_to_basic("GlcNAc") == "HexNAc"
    assert map_to_basic("Fuc") == "dHex"
    assert map_to_basic("GlcA") == "HexA"
    assert map_to_basic("GlcA3S") == "HexAOS"
    assert map_to_basic("Gal6S") == "HexOS"
    assert map_to_basic("GlcNAc6S") == "HexNAcOS"
    assert map_to_basic("GlcNS") == "HexNS"
    assert map_to_basic("Man6P") == "HexOP"
    assert map_to_basic("GlcNAc6P") == "HexNAcOP"
    assert map_to_basic("a2-3/6/8/9") == "?1-?"
    assert [map_to_basic(x) for x in ("Tal", "Ido", "6dTal", "GulA", "IdoNAc", "AltA2S")] == ["Hex", "Hex", "dHex", "HexA", "HexNAc", "HexAOS"]
    # the rarer enantiomer is of the same class, and a residue without a class keeps its prefix
    assert [map_to_basic(x) for x in ("D-Rha", "L-Gal", "L-IdoA2S", "D-Neu5Ac")] == ["dHex", "Hex", "HexAOS", "D-Neu5Ac"] and map_to_basic("L-IdoA2S", obfuscate_ptm = False) == "HexA2S"
    assert structure_to_basic("D-Rha(a1-3)D-Rha(a1-2)D-Fuc") == "dHex(?1-?)dHex(?1-?)dHex"


def test_glycan_to_composition_furanoses_and_ketoses():
    # a furanose (Araf), a ketose (Fru) and apiose have the formula of their class, as Galf has that of Hex, so they no longer leave the composition empty
    assert [map_to_basic(x) for x in ("Araf", "Xylf", "Ribf", "Glcf", "Fucf", "GalfNAc", "Fru", "Fruf", "L-Psif", "Xulf", "D-Apif")] == ["Pen", "Pen", "Pen", "Hex", "dHex", "HexNAc", "Hex", "Hex", "Hex", "Pen", "Pen"]
    assert [map_to_basic(x) for x in ("Kdof", "5dAraf", "Sedf")] == ["Kdof", "5dAraf", "Sedf"]  # no class has their formula
    assert glycan_to_composition("Araf(a1-5)Araf(a1-3)Gal") == {'Pen': 2, 'Hex': 1}
    assert glycan_to_composition("Glc(a1-2)Fru") == glycan_to_composition("Fruf(b2-1)Glc") == {'Hex': 2}
    assert glycan_to_composition("Fruf6Ac(b2-1)Glc") == {'Hex': 2, 'Ac': 1}
    assert structure_to_basic("Araf(a1-5)Araf") == "Pen(?1-?)Pen"
    # and a dataset mixing structures and compositions counts them in the column of the composition's class
    for glycan, cls, n in (("Araf(a1-5)Araf", "Pen", 2), ("Fruf(b2-1)Glc", "Hex", 2), ("Ara(a1-5)Ara", "Pen", 2)):
        assert annotate_dataset([glycan, "Hex3Pen1"], feature_set = ["exhaustive"], condense = False)[cls].iloc[0] == n
    # their modified forms too, as Galf6P is HexOP
    assert [map_to_basic(x) for x in ("Fruf6P", "Fruf6S", "GalfNAc4S", "Fru1Ac")] == ["HexOP", "HexOS", "HexNAcOS", "Fru1Ac"] and map_to_basic("Fruf6P", obfuscate_ptm = False) == "Hex6P"
    # the class wildcard matches them, so a glycan still matches its basic structure, but de_wildcard_glycoletter draws none of them
    assert all(map_to_basic(x) == cls and x in get_possible_monosaccharides(cls) for cls, forms in OTHER_FORMS.items() for x in forms)
    for glycan in ("Fruf(b2-1)Glc", "Glc(a1-2)Fru", "Araf(a1-5)Araf", "GalfNAc4S(b1-3)Gal", "Fruf6P(b2-1)Glc", "Fucf(a1-3)Glc"):
        assert compare_glycans(glycan, structure_to_basic(glycan)) and compare_glycans(structure_to_basic(glycan), glycan)
    assert not {de_wildcard_glycoletter(cls) for cls in OTHER_FORMS for _ in range(50)} & set().union(*OTHER_FORMS.values())
    # the composition weighs what the molecule did (a fructan, an arabinan)
    assert glycan_to_mass("Fruf(b2-1)Fruf(b2-1)Glc") == pytest.approx(504.169, abs = 1e-3)
    assert glycan_to_mass("Fruf(b2-1)Fruf(b2-1)Glc", sample_prep = 'permethylated') == pytest.approx(658.3412, abs = 1e-3)
    assert glycan_to_mass("Araf(a1-5)Araf(a1-3)Gal", sample_prep = 'peracetylated') == pytest.approx(glycan_to_mass("Ara(a1-5)Ara(a1-3)Gal", sample_prep = 'peracetylated'))


def test_glycan_to_composition_deoxy_hexnac():
    # a 6-deoxy-HexNAc (QuiNAc, FucNAc, RhaNAc) has its own mass class, dHexNAc, so its glycans no longer get an empty composition
    assert [map_to_basic(x) for x in ("QuiNAc", "L-QuiNAc", "FucNAc", "D-FucNAc", "RhaNAc", "6dTalNAc", "6dAltNAc", "FucfNAc", "D-FucfNAc")] == ["dHexNAc"] * 9
    assert glycan_to_composition("QuiNAc(b1-3)Gal") == {'dHexNAc': 1, 'Hex': 1}
    assert glycan_to_composition("D-FucNAc(a1-3)D-FucNAc(a1-4)GlcNAc") == {'dHexNAc': 2, 'HexNAc': 1}
    assert glycan_to_composition("FucNAc4Ac(a1-3)FucNAc-ol") == {'dHexNAc': 2, 'Ac': 1}
    assert glycan_to_composition("QuiNAc4NAc(b1-3)Gal") == {}  # a second amine has no mass class
    assert structure_to_basic("QuiNAc(b1-3)Gal") == "dHexNAc(?1-?)Hex"
    # compositions name it, and it weighs what the molecule does
    assert canonicalize_composition("Hex1dHexNAc2") == {'Hex': 1, 'dHexNAc': 2}
    assert composition_to_mass({'dHexNAc': 1}) == pytest.approx(composition_to_mass({'HexNAc': 1}) - 15.994915, abs = 1e-4)
    for prep, delta in (("underivatized", "O"), ("permethylated", "CH2O"), ("peracetylated", "C2H2O2")):  # the 6-OH it lacks, and the cap a derivatization puts on it
        for glycan, n in (("QuiNAc(b1-3)Gal", 1), ("D-FucNAc(a1-3)D-FucNAc(a1-4)GlcNAc", 2), ("RhaNAc(a1-2)Rha(a1-3)QuiNAc", 2)):
            assert glycan_to_mass(glycan, sample_prep = prep) == pytest.approx(glycan_to_mass(glycan.replace("QuiNAc", "GlcNAc").replace("FucNAc", "GalNAc").replace("RhaNAc", "ManNAc"), sample_prep = prep) - n * calculate_adduct_mass(delta), abs = 1e-3)
    # the class wildcard matches its members, and draws a common one
    assert {"QuiNAc", "FucNAc", "D-FucNAc", "FucfNAc"} <= get_possible_monosaccharides("dHexNAc")
    assert compare_glycans("QuiNAc(b1-3)Gal", "dHexNAc(b1-3)Hex")
    assert {de_wildcard_glycoletter("dHexNAc") for _ in range(50)} <= {"QuiNAc", "FucNAc", "RhaNAc"}


def test_mask_rare_glycoletters():
    glycans = [
        "Neu5Ac(a2-3)Gal(b1-4)GlcNAc",
        "Neu5Ac(a2-3)Gal(b1-4)GlcNAc",
        "Neu5Ac(a2-6)Gal(b1-4)GlcNAc",
        "Gal(b1-4)GlcNAc",
        "Man6P(a1-2)Man(a1-2)Man(a1-3)[Man(a1-2)Man(a1-3)[Man(a1-2)Man(a1-6)]Man(a1-6)]Man(b1-4)GlcNAc(b1-4)GlcNAc",
        "RareSugar(a1-2)GlcNAc",
        "GlcNAc(a1-2)WeirdSugar"
    ]

    # Test with default thresholds
    result = mask_rare_glycoletters(glycans)
    assert "RareSugar" not in result[5]
    assert "Monosaccharide" in result[5]
    # Test with custom thresholds
    result = mask_rare_glycoletters(glycans, thresh_monosaccharides=2)
    assert "Neu5Ac" in result[0]  # Occurs twice, should remain
    assert "Man6P" not in result[4]  # Occurs once, should be masked
    # Only whole glycoletters are masked, so a rare Alt leaves 6dAlt intact
    assert mask_rare_glycoletters(["6dAlt(a1-3)Gal", "6dAlt(a1-3)Gal", "Alt(a1-3)Gal"], thresh_monosaccharides = 1, thresh_linkages = 0) == ["6dAlt(a1-3)Gal", "6dAlt(a1-3)Gal", "Monosaccharide(a1-3)Gal"]


def test_mz_to_composition():
    # with a linkage-specific derivatization, each way of linking the sialic acids is a composition of its own mass (H5N4E1L1 at [M+Na]+ after EEA)
    assert sialic_linkage_splits({'Hex': 1, 'Neu5Ac': 2}) == [{'Hex': 1, 'Neu5Ac_a2-6': 2}, {'Hex': 1, 'Neu5Ac_a2-6': 1, 'Neu5Ac_a2-3': 1}, {'Hex': 1, 'Neu5Ac_a2-3': 2}]
    assert mz_to_composition(2272.82, max_charge = 1, glycan_class = 'N', mass_tolerance = 0.02, extras = ['adduct'], adduct_ions = ['Na+'],
                             sialic_derivatization = 'EEA') == [{'Hex': 5, 'HexNAc': 4, 'Neu5Ac_a2-6': 1, 'Neu5Ac_a2-3': 1}]
    # Test O-glycan mass
    result = mz_to_composition(
        675,
        max_charge=-2,
        mass_value='monoisotopic',
        glycan_class='O',
        mass_tolerance=0.5,
        modification="reduced",
        filter_out = {'Kdn'}
    )
    expected = [{'Neu5Ac': 1, 'Hex': 1, 'HexNAc': 1}]
    assert result == expected
    # The tolerance unit is case-insensitive, so 'da' is not read as ppm
    assert mz_to_composition(675, max_charge = -2, glycan_class = 'O', mass_tolerance = 0.5, tolerance_unit = 'da',
                             modification = "reduced", filter_out = {'Kdn'}) == expected
    # return_all lists every hit with its ion and error, as GlycoMod does, the first-hit composition first
    hits = mz_to_composition(675, max_charge = -2, glycan_class = 'O', mass_tolerance = 0.5, modification = "reduced", filter_out = {'Kdn'}, return_all = True)
    assert hits.columns.tolist() == ['composition', 'ion', 'mz', 'error_ppm'] and canonicalize_composition(hits['composition'].iloc[0]) == expected[0]
    assert hits['ion'].iloc[0] == '[M-H]-' and np.allclose(hits['error_ppm'], (675 - hits['mz']) / hits['mz'] * 1e6)
    result = mz_to_composition(
        675,
        max_charge=-2,
        mass_value='monoisotopic',
        glycan_class='all',
        mass_tolerance=0.5,
        modification="reduced",
        adduct="H2O",
        extras=["adduct"]
    )
    result = mz_to_composition(
        698,
        max_charge=+2,
        mass_value='monoisotopic',
        glycan_class='all',
        mass_tolerance=0.5,
        modification="reduced",
        filter_out = {'Kdn'},
        extras=["adduct"]
    ),
    mz_to_composition(
        675,
        max_charge=-2,
        mass_value = 'monoisotopic',
        glycan_class = 'all',
        mass_tolerance = 0.5,
        modification="reduced",
        adduct = "H2O",
        extras = ["adduct"],
        deprioritized = None
    )
    result = mz_to_composition(
        675,
        max_charge=-2,
        mass_value = 'monoisotopic',
        glycan_class = 'O',
        mass_tolerance = 0.5,
        modification="reduced",
        filter_out = {'Kdn'},
        deprioritized = {"Hex", "HexNAc", "Neu5Ac"}
    )
    # Test mass_tag: same composition shifted by reducing-end label mass (e.g., 2AA = 137.14 Da)
    result = mz_to_composition(
        675 + 137.14,
        max_charge=-2,
        mass_value = 'monoisotopic',
        glycan_class = 'O',
        mass_tolerance = 0.5,
        modification="reduced",
        filter_out = {'Kdn'},
        mass_tag = 137.14
    )
    assert result == [{'Neu5Ac': 1, 'Hex': 1, 'HexNAc': 1}]
    # Test doubly-charged mixed ion: [M-H+Acetate]2- in negative mode
    comp = {'Neu5Ac': 1, 'Hex': 1, 'HexNAc': 1}
    neutral = composition_to_mass(comp, modification = 'reduced')
    mixed_mz = (neutral - PROTON_MASS + mass_dict['Acetate']) / 2
    result = mz_to_composition(
        mixed_mz,
        max_charge=-2,
        mass_value = 'monoisotopic',
        glycan_class = 'O',
        mass_tolerance = 0.5,
        modification = 'reduced',
        filter_out = {'Kdn'},
        extras = ["adduct"]
    )
    assert result == [comp]
    # A neutral adduct (CH3CN) needs the charge carrier, a 1- anion carries its electron
    ions = get_ion_mzs(neutral, max_charge = -2, adducts = ['Acetonitrile', 'Cl-'])
    assert abs(ions['[M+Acetonitrile-H]-'] - (neutral + mass_dict['Acetonitrile'] - PROTON_MASS)) < 1e-9
    assert abs(ions['[M+Acetonitrile-2H]2-'] - (neutral + mass_dict['Acetonitrile'] - 2 * PROTON_MASS) / 2) < 1e-9
    assert '[M+2Acetonitrile]2-' not in ions and abs(ions['[M+Cl]-'] - neutral - calculate_adduct_mass('Cl') - 0.00054858) < 1e-6
    assert abs(get_ion_mzs(neutral, max_charge = 1, adducts = 'Trifluoroacetic acid')['[M+Trifluoroacetic acid+H]+'] - neutral - calculate_adduct_mass('C2HF3O2') - PROTON_MASS) < 1e-6
    avg = composition_to_mass(comp, mass_value = 'average', modification = 'reduced')
    assert abs(get_ion_mzs(avg, max_charge = -1, adducts = 'Cl-', mass_value = 'average')['[M+Cl]-'] - avg - calculate_adduct_mass('Cl', mass_value = 'average') - 0.00054858) < 1e-5
    assert mz_to_composition(avg + 35.45355, max_charge = -1, mass_value = 'average', glycan_class = 'O', mass_tolerance = 0.05, modification = 'reduced', extras = 'adduct', adduct_ions = 'Cl-') == [comp]
    # an ion of the other charge takes one proton more the other way ([M+Na-2H]-, [M+Cl+2H]+); it was added with the mode's protons, giving ions of the wrong charge ('[M+Na]-' at M + 22.99)
    na = get_ion_mzs(neutral, max_charge = -2, adducts = 'Na+')
    assert abs(na['[M+Na-2H]-'] - (neutral + mass_dict['Na+'] - 2 * PROTON_MASS)) < 1e-9 and abs(na['[M+Na-3H]2-'] - (neutral + mass_dict['Na+'] - 3 * PROTON_MASS) / 2) < 1e-9 and '[M+2Na]2-' not in na
    assert abs(get_ion_mzs(neutral, max_charge = 1, adducts = 'Cl-')['[M+Cl+2H]+'] - (neutral + mass_dict['Cl-'] + 2 * PROTON_MASS)) < 1e-9
    # a divalent cation takes the place of two protons, beside a monovalent one listed after it
    ca = get_ion_mzs(neutral, max_charge = 3, adducts = ['Ca2+', 'Na+'])
    for ion, mz in (('[M+Ca-H]+', neutral + mass_dict['Ca2+'] - PROTON_MASS), ('[M+Ca]2+', (neutral + mass_dict['Ca2+']) / 2), ('[M+Ca+H]3+', (neutral + mass_dict['Ca2+'] + PROTON_MASS) / 3), ('[M+Na+H]2+', (neutral + mass_dict['Na+'] + PROTON_MASS) / 2)):
        assert abs(ca[ion] - mz) < 1e-9
    assert '[M+2Ca]2+' not in ca and abs(get_ion_mzs(neutral, max_charge = -1, adducts = 'Ca2+')['[M+Ca-3H]-'] - (neutral + mass_dict['Ca2+'] - 3 * PROTON_MASS)) < 1e-9
    assert mz_to_composition((neutral + mass_dict['Ca2+']) / 2, max_charge = 2, glycan_class = 'O', mass_tolerance = 2, tolerance_unit = 'ppm', modification = 'reduced', extras = 'adduct', adduct_ions = 'Ca2+') == [comp]
    assert mz_to_composition(neutral + mass_dict['Na+'] - 2 * PROTON_MASS, max_charge = -1, glycan_class = 'O', mass_tolerance = 10, tolerance_unit = 'ppm', modification = 'reduced', extras = 'adduct', adduct_ions = 'Na+') == [comp]
    animal = df_glycan[df_glycan.Kingdom.apply(lambda x: 'Animalia' in x)]
    assert match_composition_relaxed({'Hex': 1, 'HexNAc': 1}, glycan_class = 'O', df_use = animal) == match_composition_relaxed({'Hex': 1, 'HexNAc': 1}, glycan_class = 'O')
    # A single adduct, extra, or monosaccharide may be passed as a bare string; 'Na+' used to be iterated as 'N', 'a', '+' (KeyError) and a bare filter_out/deprioritized raised AttributeError
    assert get_ion_mzs(neutral, max_charge = 2, adducts = 'Na+') == get_ion_mzs(neutral, max_charge = 2, adducts = ['Na+'])
    assert mz_to_composition(1046.4, max_charge = 1, extras = 'adduct', adduct_ions = 'Na+') == mz_to_composition(1046.4, max_charge = 1, extras = ['adduct'], adduct_ions = ['Na+'])
    assert mz_to_composition(675, glycan_class = 'O', modification = 'reduced', filter_out = 'Kdn') == expected
    assert mz_to_composition(675, glycan_class = 'O', modification = 'reduced', deprioritized = 'Neu5Ac') == mz_to_composition(675, glycan_class = 'O', modification = 'reduced', deprioritized = {'Neu5Ac'})
    # Test custom df_use
    result = mz_to_composition(
        675,
        max_charge=-2,
        mass_value = 'monoisotopic',
        glycan_class = 'O',
        mass_tolerance = 0.5,
        modification = "reduced",
        filter_out = {'Kdn'},
        df_use = df_glycan
    )
    expected = [{'Neu5Ac': 1, 'Hex': 1, 'HexNAc': 1}]
    assert result == expected


def test_compositions_to_structures():
    composition = {'Hex': 3, 'HexNAc': 2}
    result = compositions_to_structures(
        [composition],
        glycan_class='N',
        kingdom='Animalia'
    )
    # Should return DataFrame with N-glycan structures matching composition
    assert isinstance(result, pd.DataFrame)
    assert 'glycan' in result.columns
    # Verify returned glycans have correct composition
    for glycan in result['glycan']:
        comp = glycan_to_composition(glycan)
        assert comp['Hex'] == 3
        assert comp['HexNAc'] == 2
    composition = {'Hex': 3, 'HexNAc': 2, 'dHex': 10}
    result = compositions_to_structures(
        [composition],
        glycan_class='N',
        kingdom='Animalia',
        verbose=True
    )


def test_match_composition_relaxed():
    # a composition with linkage-resolved sialic acids only takes structures with these linkages, and sets unknown ones where it decides them
    a2 = "Neu5Ac(a2-3/6)Gal(b1-4)GlcNAc(b1-2)Man(a1-3)[Neu5Ac(a2-3)Gal(b1-4)GlcNAc(b1-2)Man(a1-6)]Man(b1-4)GlcNAc(b1-4)GlcNAc"
    assert resolve_sialic_linkages(a2, 'H5N4E1L1') == a2.replace('a2-3/6', 'a2-6')
    assert resolve_sialic_linkages(a2, 'H5N4A2') == a2 and resolve_sialic_linkages(a2, 'H5N4E2') is None
    assert resolve_sialic_linkages(a2.replace('(a2-3)', '(a2-3/6)'), 'H5N4E1L1') == a2.replace('(a2-3)', '(a2-3/6)')  # which arm is open
    assert resolve_sialic_linkages("Neu5Ac(a2-8)Neu5Ac(a2-3/6)Gal(b1-4)Glc", 'H2L2') == "Neu5Ac(a2-8)Neu5Ac(a2-3)Gal(b1-4)Glc"
    result = match_composition_relaxed('H5N4E2', glycan_class = 'N')
    assert result and all(glycan_to_composition(g, sialic_linkage = True) == {'Hex': 5, 'HexNAc': 4, 'Neu5Ac_a2-6': 2} for g in result)
    composition = {'Hex': 3, 'HexNAc': 2}
    result = match_composition_relaxed(
        composition,
        glycan_class='N',
        kingdom='Animalia'
    )
    # Should return list of glycan strings
    assert isinstance(result, list)
    # Each glycan should match the composition
    for glycan in result:
        comp = glycan_to_composition(glycan)
        assert comp['Hex'] == 3
        assert comp['HexNAc'] == 2


def test_stemify_dataset():
    df = pd.DataFrame({
        'glycan': [
            "Neu5Ac(a2-3)Gal(b1-4)GlcNAc",
            "Neu5Ac9Ac(a2-3)Gal6S(b1-4)GlcNAc",
            "Man(a1-3)[Man(a1-6)]Man"
        ]
    })

    result = stemify_dataset(df, rarity_filter=1)

    # Check modifications are removed
    assert "Neu5Ac(a2-3)Gal(b1-4)GlcNAc" in result['glycan'].values
    assert "6S" not in result['glycan'].str.cat()
    assert "5Ac9Ac" not in result['glycan'].str.cat()
    # A frequent modified monosaccharide keeps its modification as a whole glycan, too
    assert stemify_dataset(pd.DataFrame({'glycan': ['Neu5Ac9Ac', 'Neu5Ac9Ac']})).glycan.tolist() == ['Neu5Ac9Ac', 'Neu5Ac9Ac']


def test_composition_to_mass():
    # elemental formulas weigh exactly what composition_to_mass and glycan_to_mass weigh
    assert get_formula('H5N4') == 'C62H104N4O46'
    assert get_formula('H5N4F1A2', sample_prep = 'permethylated') == 'C131H230N6O66'
    assert get_formula('H3N4F1', modification = '2AB') == 'C63H102N6O40'
    assert get_formula('H5N4F1', peptide = 'EEQYNSTYR') == 'C118H184N18O69'
    for comp, kwargs in [('H5N4E1L1', {'sialic_derivatization': 'EEA', 'adduct': 'Na'}), ({'Hex': 2, 'Ac': 1, 'Me': 1, 'S': 1}, {'sample_prep': 'permethylated', 'modification': '2AA'}),
                         ('H2N1P1', {'sample_prep': 'peracetylated', 'modification': 'reduced'}), ('H5N4F1', {'sample_prep': 'deuteropermethylated', 'modification': 'reduced_D'}), ('H3N2', {'modification': 'APTS'}),
                         ('H3N2', {'sample_prep': 'permethylated', 'modification': 'aminoxyTMT'}), ('H3N2', {'modification': 'GirardP', 'adduct': 'Na'})]:
        assert abs(calculate_adduct_mass(get_formula(comp, **kwargs)) - composition_to_mass(comp, **kwargs)) < 1e-9
    with pytest.raises(ValueError, match = 'no elemental formula'):
        get_formula('H5N4', adduct = 22.99)
    # any input gives the molecule glycan_to_mass weighs: sequences in any nomenclature, compositions in any format, formulas (H5N4 reads as a composition, not as a hydride)
    g = 'Neu5Ac(a2-6)Gal(b1-4)GlcNAc(b1-2)Man(a1-3)[Neu5Ac(a2-3)Gal(b1-4)GlcNAc(b1-2)Man(a1-6)]Man(b1-4)GlcNAc(b1-4)[Fuc(a1-6)]GlcNAc'
    assert {get_formula(x) for x in ['H5N4', {'Hex': 5, 'HexNAc': 4}, 'HexNAc(4)Hex(5)', 'C62H104N4O46']} == {'C62H104N4O46'} and get_formula(g) == get_formula('H5N4F1A2') == get_formula('FA2G2S2')
    for glycan, kwargs in [(g, {'sialic_derivatization': 'EE', 'modification': '2AB'}), ('Kdo(a2-4)Kdo', {'sample_prep': 'permethylated'}), ('Gal(b1-3)GalNAc-ol', {'sample_prep': 'permethylated'}),
                           ('GlcNAc(b1-6)Man6P', {'sample_prep': 'peracetylated'}), ('Gal(b1-4)GlcNAc', {'peptide': 'NGT', 'adduct': 'Na'}),
                           ('Kdo(a2-4)Kdo', {'sample_prep': 'deuteropermethylated'}), ('Gal(b1-3)GalNAc-ol', {'sample_prep': 'deuteropermethylated'}),
                           ('Rib5P-ol(1-3)Rib-ol', {}), ('{OP}Man(a1-2)Man', {'sample_prep': 'peracetylated'})]:  # sialic products, the atom path, an alditol, a phosphodiester, a glycopeptide, both deuteropermethylated, an inner alditol, and a floating phosphate (no molecule, so the composition stands)
        assert abs(calculate_adduct_mass(get_formula(glycan, **kwargs)) - glycan_to_mass(glycan, **kwargs)) < 1e-9
    with pytest.raises(ValueError, match = 'whole molecule'):
        get_formula('C62H104N4O46', sample_prep = 'permethylated')
    with pytest.raises(ValueError, match = 'whole molecule'):
        get_formula('C62H104N4O46', sample_prep = 'deuteropermethylated')
    assert get_formula('H3N2', modification = 'reduced_D') == get_formula('C34H59DN2O26') == 'C34H59DN2O26'  # a formula with deuterium reads back as one
    azido = {'Hex': 2, 'Neu5Ac': 1, '+N3': 1, '-H': 1}  # formula keys are added as written
    assert get_formula(azido) == 'C23H38N4O19' and abs(calculate_adduct_mass(get_formula(azido)) - composition_to_mass(azido)) < 1e-9
    # metabolic chemical reporter residues: an azidoacetyl swaps one H of the acetyl for N3, an aminoacetyl adds NH
    for res, base, change in [('HexNAz', 'HexNAc', 'N3-H'), ('HexNGly', 'HexNAc', 'NH'), ('Neu5Az', 'Neu5Ac', 'N3-H'), ('Neu5Gly', 'Neu5Ac', 'NH')]:
        comp = {'Hex': 5, 'HexNAc': 4, res: 1}
        assert abs(composition_to_mass(comp) - composition_to_mass({'Hex': 5, 'HexNAc': 4} | {base: 1 + 4 * (base == 'HexNAc')}) - calculate_adduct_mass(change)) < 1e-6
        for prep in ['underivatized', 'permethylated', 'peracetylated']:
            assert abs(calculate_adduct_mass(get_formula(comp, sample_prep = prep)) - composition_to_mass(comp, sample_prep = prep)) < 1e-6
    assert canonicalize_composition('H5N4NeuGly2') == {'Hex': 5, 'HexNAc': 4, 'Neu5Gly': 2} and canonicalize_composition('Hex(1)HexNAz(1)Neu5Az(1)') == {'Hex': 1, 'HexNAz': 1, 'Neu5Az': 1}
    assert abs(glycan_to_mass('Neu5Az(a2-3)Gal(b1-3)GalNAz', sample_prep = 'permethylated') - composition_to_mass({'Hex': 1, 'HexNAz': 1, 'Neu5Az': 1}, sample_prep = 'permethylated')) < 1e-6
    assert abs(glycan_to_mass('Neu5Gly(a2-3)Gal(b1-3)GalNAc') - composition_to_mass({'Hex': 1, 'HexNAc': 1, 'Neu5Gly': 1})) < 1e-6
    with pytest.raises(ValueError, match = 'its linkage, which is unknown'):  # a linkage-specific derivatization needs every sialic linkage
        get_formula('Neu5Ac(a2-3/6)Gal(b1-4)Glc', sialic_derivatization = 'EE')
    with pytest.raises(ValueError, match = 'remove atoms the molecule does not have'):
        get_formula('Glc', adduct = '-C7')
    # linkage-specific sialic acid derivatization: H5N4E2, the main plasma N-glycan of ethyl esterified samples, at [M+Na]+ 2301.835 (Reiding et al. 2014)
    assert abs(composition_to_mass('H5N4E2', sialic_derivatization = 'EE') + 22.989221 - 2301.835) < 1e-3
    assert abs(composition_to_mass('H5N4E1L1', sialic_derivatization = 'EEA') - composition_to_mass('H5N4A2') - 28.0313 + 0.9840) < 1e-3
    assert abs(composition_to_mass('H5N4E2', sialic_derivatization = 'SALSA') - composition_to_mass('H5N4L2', sialic_derivatization = 'SALSA') - 2 * 28.0313) < 1e-3  # 28 Da per linkage (Nishikaze 2017)
    # glycoqueuing: aniline amidates every sialic acid (+75.0473), its improved form puts d5-aniline on the a2-6 ones (+5.0314 more)
    assert abs(composition_to_mass('H5N4E1L1', sialic_derivatization = 'GQ') - composition_to_mass('H5N4A2') - 2 * 75.0473) < 1e-3
    assert abs(composition_to_mass('H5N4E1L1', sialic_derivatization = 'GQ-d5') - composition_to_mass('H5N4E1L1', sialic_derivatization = 'GQ') - 5.0314) < 1e-3
    assert abs(calculate_adduct_mass(get_formula('H5N4E1L1', sialic_derivatization = 'GQ-d5')) - composition_to_mass('H5N4E1L1', sialic_derivatization = 'GQ-d5')) < 1e-6
    # 3-nitrophenylhydrazine with EDC: a hydrazide on every carboxyl (+135.0433), whatever its linkage; sialyl-Tn on the glycolic acid of an oxidative release, whose carboxyl takes one too, at [M+H]+ 841.2846 (Min et al. 2025)
    assert abs(composition_to_mass('H5N4E1L1', sialic_derivatization = '3-NPH') - composition_to_mass('H5N4A2') - 2 * 135.0433) < 1e-3
    assert abs(glycan_to_mass('Neu5Ac(a2-6)GalNAc', sialic_derivatization = '3-NPH', modification = 'glycolate') + 135.0433 + 1.0073 - 841.2846) < 1e-3
    assert abs(calculate_adduct_mass(get_formula('Neu5Gc(a2-6)GalNAc', sialic_derivatization = '3-NPH')) - glycan_to_mass('Neu5Gc(a2-6)GalNAc', sialic_derivatization = '3-NPH')) < 1e-6
    assert glycan_to_mass('Neu1Me5Ac(a2-6)GalNAc', sialic_derivatization = '3-NPH') == glycan_to_mass('Neu1Me5Ac(a2-6)GalNAc')  # a methyl ester takes no hydrazide
    assert composition_to_mass('H5N4E1L1', sialic_derivatization = ('dimethylamide', 'amide')) == composition_to_mass({'Hex': 5, 'HexNAc': 4, 'Neu5Ac_a2-6': 1, 'Neu5Ac_a2-3': 1}, sialic_derivatization = ('dimethylamide', 'amide'))
    assert composition_to_mass('H5N4E1L1') == composition_to_mass('H5N4A2')  # without a derivatization, the linkage weighs nothing
    with pytest.raises(ValueError, match = 'linkage'):
        composition_to_mass('H5N4A2', sialic_derivatization = 'EE')
    with pytest.raises(ValueError, match = 'Unknown sialic_derivatization'):
        composition_to_mass('H5N4E2', sialic_derivatization = 'XYZ')
    # Test basic composition
    comp = {'Hex': 1, 'HexNAc': 1}
    mass = composition_to_mass(comp)
    expected_mass = 383.1322  # Theoretical mass for Hex-HexNAc
    assert abs(mass - expected_mass) < 0.1
    mass = composition_to_mass(comp, adduct="H2O")
    assert abs(mass - expected_mass - 18.01) < 0.1
    # Test with modifications
    comp = {'Hex': 1, 'HexNAc': 1, 'S': 1}
    mass = composition_to_mass(comp)
    assert mass > composition_to_mass({'Hex': 1, 'HexNAc': 1})
    # a natural methyl sits where permethylation would put one; an O-acetyl blocks one methylation (net CO) and is what peracetylation would add anyway
    assert abs(composition_to_mass({'Hex': 2, 'Me': 1}, sample_prep = 'permethylated') - composition_to_mass({'Hex': 2}, sample_prep = 'permethylated')) < 1e-9
    assert abs(composition_to_mass({'Hex': 2, 'Ac': 1}, sample_prep = 'permethylated') - composition_to_mass({'Hex': 2}, sample_prep = 'permethylated') - 27.9949) < 0.001
    assert composition_to_mass({'Neu5Ac': 1, 'Hex': 2, 'Ac': 1}, sample_prep = 'peracetylated') == composition_to_mass({'Neu5Ac': 1, 'Hex': 2}, sample_prep = 'peracetylated')
    assert abs(composition_to_mass({'Hex': 2, 'Me': 1}, sample_prep = 'peracetylated') - composition_to_mass({'Hex': 2}, sample_prep = 'peracetylated') + 27.9949) < 0.001  # the methyl ether's OH is not acetylated
    # Test reducing end modification
    comp = {'Hex': 1, 'HexNAc': 1}
    base_mass = composition_to_mass(comp)
    reduced_mass = composition_to_mass(comp, modification = 'reduced')
    assert abs(reduced_mass - base_mass - 2 * 1.007825) < 0.01
    aa_mass = composition_to_mass(comp, modification = '2AA')
    assert aa_mass > base_mass
    assert abs(aa_mass - base_mass - 121.0528) < 0.01
    # An unknown modification or monosaccharide spelling has no mass, so it raises instead of silently adding 0 Da
    with pytest.raises(ValueError):
        composition_to_mass(comp, modification = 'nonexistent')
    with pytest.raises(ValueError):
        composition_to_mass({'Hex': 5, 'HexNAc': 4, 'Fuc': 1})
    # Glycopeptides: IgG1 EEQYNSTYR with G0F is 2633.0386 Da ([M+2H]2+ 1317.527); the peptide alone is 1188.5047
    assert abs(composition_to_mass('H3N4F1', peptide = 'EEQYNSTYR') - 2633.0386) < 1e-3
    assert abs(composition_to_mass({}, peptide = 'EEQYNSTYR') - 1188.5047) < 1e-3
    assert abs(glycan_to_mass('Gal(b1-3)GalNAc', peptide = 'TPAPGS') - composition_to_mass('H1N1', peptide = 'TPAPGS')) < 1e-9
    assert composition_to_mass('H5N4A2', peptide = 'NC[+C2H3NO]SK') == composition_to_mass('H5N4A2', peptide = 'NC[+57.021464]SK')
    for bad in (dict(peptide = 'PEPTIDEB'), dict(peptide = 'N[57.02]K'), dict(peptide = 'NK', sample_prep = 'permethylated'), dict(peptide = 'NK', modification = 'reduced')):
        with pytest.raises(ValueError, match = 'glycopeptide'):
            composition_to_mass('H5N4', **bad)
    # named modifications (PEPTIDE_MODIFICATIONS) weigh their deltas; a delta that loses atoms keeps its sign in the formula
    assert composition_to_mass('H5N4A2', peptide = 'NC[Carbamidomethyl]SK') == composition_to_mass('H5N4A2', peptide = 'NC[+C2H3NO]SK')
    assert composition_to_mass('H5N4A2', peptide = 'NC[Methylthio]SK') == composition_to_mass('H5N4A2', peptide = 'NC[+CH2S]SK')
    assert composition_to_mass('H5N4A2', peptide = 'NC[Carboxymethyl]SK') == composition_to_mass('H5N4A2', peptide = 'NC[+C2H2O2]SK')
    # an amine iodoacetamide alkylated twice, and the homoserine lactone and homoserine a chain cleaved behind an alkylated Met ends in (Unimod 1290, 11, and 10)
    for peptide, plain, delta in (('NVSK[Dicarbamidomethyl]', 'NVSK', 114.042927), ('GNASM[Met->Hsl]', 'GNASM', -48.003371), ('GNASM[Met->Hse]', 'GNASM', -29.992806)):
        assert abs(composition_to_mass('H5N2', peptide = peptide) - composition_to_mass('H5N2', peptide = plain) - delta) < 1e-5
    assert get_formula('H5N2', peptide = 'GNASM[Met->Hse]') == get_formula('H5N2', peptide = 'GNASM[Met->Hsl][+H2O]')
    assert get_formula('H5N4', peptide = 'N[Deamidated]GTK') == get_formula('H5N4', peptide = 'NGTK[+O-HN]') == 'C78H131N9O53'
    with pytest.raises(ValueError, match = 'Unknown peptide modification'):
        composition_to_mass('H5N4', peptide = 'N[Foo]K')
    with pytest.raises(ValueError, match = 'no elemental formula'):
        get_formula('H5N4', peptide = 'K[TMT6plex]NGT')
    # the heavy dimethyl labels weigh their isotopes over light dimethyl and, isotope-coded, have no formula either
    assert [round(composition_to_mass('H5N4', peptide = f'NGTK[{label}]') - composition_to_mass('H5N4', peptide = 'NGTK[Dimethyl]'), 6)
            for label in ('Dimethyl:2H(4)', 'Dimethyl:2H(4)13C(2)', 'Dimethyl:2H(6)13C(2)')] == [4.025107, 6.031817, 8.04437]
    with pytest.raises(ValueError, match = 'no elemental formula'):
        get_formula('H5N4', peptide = 'NGTK[Dimethyl:2H(4)]')
    # diethyl labeling (Unimod 518, light) has a formula; its 13C4 form weighs four 13C more and, isotope-coded, has none
    assert get_formula('H5N4', peptide = 'NGTK[Diethyl]') == get_formula('H5N4', peptide = 'NGTK[+C4H8]')
    assert round(composition_to_mass('H5N4', peptide = 'NGTK[Diethyl:13C(4)]') - composition_to_mass('H5N4', peptide = 'NGTK[Diethyl]'), 6) == 4.013421
    # an N-terminal carbamidomethyl Cys cyclized (Unimod 26, a delta from Cys): carbamidomethyl less NH3
    assert get_formula('H5N4', peptide = 'C[Pyro-carbamidomethyl]GLVPVLAENYNK') == get_formula('H5N4', peptide = 'C[Carbamidomethyl]GLVPVLAENYNK[-NH3]')
    assert round(composition_to_mass('H5N4', peptide = 'EEQY[AEBS]NSTYR') - composition_to_mass('H5N4', peptide = 'EEQYNSTYR'), 4) == 183.0354
    assert get_formula('H5N4', peptide = 'EEQY[AEBS]NSTYR') == get_formula('H5N4', peptide = 'EEQYNSTYR[+C8H9NO2S]')
    assert round(composition_to_mass('H5N4', peptide = 'C[Carbamidomethyl]GLVPVLAENYNK') - composition_to_mass('H5N4', peptide = 'C[Pyro-carbamidomethyl]GLVPVLAENYNK'), 6) == 17.026549
    with pytest.raises(ValueError, match = 'no elemental formula'):
        get_formula('H5N4', peptide = 'NGTK[Diethyl:13C(4)]')
    # Permethylated reduced should add extra methyl (ring-opening creates methylatable OH at C5)
    comp = {'Hex': 5, 'HexNAc': 2}
    base_perm = composition_to_mass(comp, sample_prep = 'permethylated')
    reduced_perm = composition_to_mass(comp, modification = 'reduced', sample_prep = 'permethylated')
    reduced_underiv = composition_to_mass(comp, modification = 'reduced')
    base_underiv = composition_to_mass(comp)
    assert abs(reduced_perm - base_perm - 2 * 1.007825 - 14.01565) < 0.01
    assert abs(reduced_underiv - base_underiv - 2 * 1.007825) < 0.01
    assert abs(composition_to_mass(comp, modification = 'reduced', sample_prep = 'peracetylated') - composition_to_mass(comp, sample_prep = 'peracetylated') - 2 * 1.007825 - 42.010565) < 0.01
    # Man5GlcNAc2 permethylated reduced [M+Na]+ should match literature m/z 1595
    assert abs(reduced_perm + 22.989218 - 1595.81) < 0.5
    # deuteropermethylated, each of its 24 methyls is a CD3, D3-H3 heavier: [M+Na]+ 1668.266 (23 methyls on the free reducing end)
    assert abs(composition_to_mass(comp, modification = 'reduced', sample_prep = 'deuteropermethylated') + 22.989218 - 1668.2658) < 0.001
    assert abs(composition_to_mass(comp, sample_prep = 'deuteropermethylated', mass_value = 'average') - composition_to_mass(comp, sample_prep = 'permethylated', mass_value = 'average') - 23 * 3.018486) < 1e-6
    with pytest.raises(ValueError, match = 'lactone'):
        composition_to_mass('H5N4E2', sample_prep = 'deuteropermethylated', sialic_derivatization = 'EE')
    with pytest.raises(ValueError, match = 'underivatized'):
        composition_to_mass('H5N4E2', sample_prep = 'peracetylated', sialic_derivatization = 'GQ')
    # deuteropermethylated, an amide's two N-H get CD3 and a dimethylamide's methyls stay CH3
    sialyl = {'Hex': 5, 'HexNAc': 4, 'Neu5Ac': 2}
    assert abs(composition_to_mass(sialyl, sample_prep = 'deuteropermethylated', sialic_derivatization = ('amide', 'amide')) - composition_to_mass(
        sialyl, sample_prep = 'deuteropermethylated', sialic_derivatization = ('dimethylamide', 'dimethylamide')) - 4 * 3.018830) < 1e-4
    assert abs(calculate_adduct_mass(get_formula(sialyl, sample_prep = 'deuteropermethylated', sialic_derivatization = ('amide', 'amide'))) - composition_to_mass(
        sialyl, sample_prep = 'deuteropermethylated', sialic_derivatization = ('amide', 'amide'))) < 1e-6
    assert sialic_linkage_splits(sialyl, sialic_derivatization = 'GQ') == [sialyl]
    with pytest.raises(ValueError, match = 'deuteropermethylated'):  # an unknown sample prep lists the known ones
        composition_to_mass(comp, sample_prep = 'permethylated_d3')
    # reductive amination opens the ring like reduction does (C5-OH), and permethylation also caps the label's acid or amide
    assert abs(composition_to_mass('H3N2', modification = '2AB', sample_prep = 'permethylated') - 1310.7096) < 0.001
    assert abs(composition_to_mass('H3N2', modification = '2AA', sample_prep = 'peracetylated') - 1703.5495) < 0.001
    # 2-aminopyridine (PA) adds C5H6N2 minus O, 78.058 Da: PA-Man9GlcNAc2 [M+H]+ 1961.71
    assert abs(composition_to_mass('H9N2', modification = 'PA') + 1.007276 - 1961.7102) < 0.001
    assert get_formula('H3N2', modification = 'PA') == 'C39H64N4O25'
    assert mz_to_composition(989.39, max_charge = 1, modification = 'PA', glycan_class = 'N') == [{'Hex': 3, 'HexNAc': 2}]
    # a benzyl glycoside (CORA's Bn-GalNAc) adds C7H6 and keeps its ring, so its C1-OH is no longer derivatized; permethylated, it sits C6H4 (76.0313) above the free glycan and 60.000 above the alditol
    for sample_prep, formula in [('underivatized', 'C15H21NO6'), ('permethylated', 'C19H29NO6'), ('peracetylated', 'C21H27NO9')]:
        assert get_formula('GalNAc', sample_prep = sample_prep, modification = 'benzyl') == formula
        assert abs(glycan_to_mass('GalNAc', sample_prep = sample_prep, modification = 'benzyl') - calculate_adduct_mass(formula)) < 1e-9
    assert abs(composition_to_mass('H1N1A1', sample_prep = 'permethylated', modification = 'benzyl') - composition_to_mass('H1N1A1', sample_prep = 'permethylated', modification = 'reduced') - 60.0000) < 1e-3
    # O-glycans released oxidatively keep their Ser as a glycolic acid glycoside (+C2H2O2) and their Thr as a lactic acid glycoside (+C3H4O2): ring kept, the acid methyl-esterified by permethylation in place of the C1-OH's cap, not acetylated
    for modification, formulas in [('glycolate', ('C10H17NO8', 'C15H27NO8', 'C16H23NO11')), ('lactate', ('C11H19NO8', 'C16H29NO8', 'C17H25NO11'))]:
        for sample_prep, formula in zip(('underivatized', 'permethylated', 'peracetylated'), formulas):
            assert get_formula('GalNAc', sample_prep = sample_prep, modification = modification) == formula
            assert abs(glycan_to_mass('GalNAc', sample_prep = sample_prep, modification = modification) - calculate_adduct_mass(formula)) < 1e-9
    # Kelly and Ashwood 2026 (Skyline, GPST000629): (NeuAc)1 (GalNAc-Ser)1 570.1908, (NeuAc)1 (GalNAc-Thr)1 584.2065
    assert abs(glycan_to_mass('Neu5Ac(a2-6)GalNAc', modification = 'glycolate') - 570.1908) < 1e-3
    assert abs(composition_to_mass('H0N1A1', modification = 'lactate') - 584.2065) < 1e-3
    # NaBD4 reduction adds HD, one D above NaBH4; APTS labels by reductive amination (label minus O), aminoxyTMT0 (C15H30N4O3) and Girard's P as oxime and hydrazone (label minus H2O)
    assert abs(composition_to_mass('H5N4', modification = 'reduced_D') - composition_to_mass('H5N4', modification = 'reduced') - 1.006277) < 1e-6
    assert abs(composition_to_mass('H3N2', modification = 'APTS') - composition_to_mass('H3N2') - 440.9647) < 1e-3
    assert abs(composition_to_mass('H3N2', modification = 'aminoxyTMT') - composition_to_mass('H3N2') - 296.2212) < 1e-3
    # Girard's P carries its own charge: its [M]+ is the glycan plus C7H8N3+, which the mode's proton completes
    assert abs(composition_to_mass('H3N2', modification = 'GirardP') + PROTON_MASS - composition_to_mass('H3N2') - calculate_adduct_mass('C7H8N3') + 0.00054858) < 1e-6
    # RapiFluor-MS and InstantPC label the glycosylamine as a urea: FA2 with RFMS is the [M+2H]2+ at 887.8698 of GPST000705
    assert abs(composition_to_mass('H3N2', modification = 'RFMS') - composition_to_mass('H3N2') - 311.17461) < 1e-5 and abs(composition_to_mass('H3N2', modification = 'InstantPC') - composition_to_mass('H3N2') - 261.14773) < 1e-5
    assert mz_to_composition(887.8698, max_charge = 2, glycan_class = 'N', modification = 'RFMS') == [{'Hex': 3, 'HexNAc': 4, 'dHex': 1}]
    for kwargs in [{'sample_prep': 'permethylated', 'modification': 'RFMS'}, {'sample_prep': 'peracetylated', 'modification': 'InstantPC'}]:
        assert abs(calculate_adduct_mass(get_formula('H3N2', **kwargs)) - composition_to_mass('H3N2', **kwargs)) < 1e-9
    # RFMS keeps the ring and caps its urea's NH on the dye and its amide: two methyls above the free glycan's, as its NH at C1 takes the C1-OH's
    assert abs(composition_to_mass('H3N2', sample_prep = 'permethylated', modification = 'RFMS') - composition_to_mass('H3N2', sample_prep = 'permethylated') - calculate_adduct_mass('C19H25N5O')) < 1e-9
    for mz, charge, kwargs, comp in [(1646.2839, 1, {'sample_prep': 'deuteropermethylated', 'modification': 'reduced'}, {'Hex': 5, 'HexNAc': 2}), (1112.8001, -2, {'modification': 'APTS'}, {'Hex': 5, 'HexNAc': 4, 'dHex': 1}),
                                     (1774.6635, 1, {'modification': 'GirardP'}, {'Hex': 5, 'HexNAc': 4}), (1260.5094, 2, {'modification': 'aminoxyTMT'}, {'Hex': 5, 'HexNAc': 4, 'Neu5Ac': 2}),
                                     (1788.6647, -1, {'modification': 'reduced_D'}, {'Hex': 5, 'HexNAc': 4, 'dHex': 1})]:
        assert mz_to_composition(mz, max_charge = charge, glycan_class = 'N', **kwargs) == [comp]
    assert abs(composition_to_mass({'Kdn': 1, 'Hex': 1}, sample_prep = 'peracetylated', mass_value = 'average') - calculate_adduct_mass('C33H44O23', mass_value = 'average')) < 1e-4
    assert abs(composition_to_mass('H5N4F1A2', mass_value = 'average') - calculate_adduct_mass('C90H148N6O66', mass_value = 'average')) < 1e-4
    with pytest.raises(ValueError):  # 'H' is Hex in shorthand, not the hydrogen row of mz_to_composition.csv
        composition_to_mass({'H': 5})
    with pytest.raises(ValueError, match = 'No masses for sample_prep'):
        composition_to_mass({'Hex': 1}, sample_prep = 'perbenzoylated')


def test_condense_composition_matching():
    glycans = [
        "Gal(b1-4)GlcNAc",
        "Gal(b1-4)GlcNAc",  # Duplicate
        "Gal(?1-4)GlcNAc",  # Similar but with wildcard
        "Man(a1-3)GlcNAc"   # Different structure
    ]
    result = condense_composition_matching(glycans)
    # Should remove duplicates and similar structures with wildcards
    assert len(result) < len(glycans)
    assert "Gal(b1-4)GlcNAc" in result
    assert "Man(a1-3)GlcNAc" in result
    assert condense_composition_matching(["Gal(?1-4)GlcNAc", "Gal(b1-4)GlcNAc", "Gal(a1-4)GlcNAc"]) == ["Gal(b1-4)GlcNAc", "Gal(a1-4)GlcNAc"]


def test_get_unique_topologies():
    composition = {'Hex': 3, 'HexNAc': 2}
    result = get_unique_topologies(
        composition,
        glycan_type='N',
        taxonomy_value='Animalia'
    )
    # Should return list of unique topology strings
    assert isinstance(result, list)
    # Each topology should match the original composition
    for topology in result:
        comp = glycan_to_composition(topology)
        assert comp['Hex'] == 3
        assert comp['HexNAc'] == 2
    # with universal replacer
    composition = {'Hex': 3, 'HexNAc': 2, 'dHex': 1}
    result = get_unique_topologies(
        composition,
        glycan_type='N',
        taxonomy_value='Animalia',
        universal_replacers={'dHex': 'Fuc'}
    )
    assert isinstance(result, list)
    for topology in result:
        comp = glycan_to_composition(topology)
        assert comp['Hex'] == 3
        assert comp['HexNAc'] == 2
        assert 'Fuc' in topology
    assert get_unique_topologies({'Hex': 99}, 'N') == get_unique_topologies('H99', 'N') == []  # a composition without structures
    assert get_unique_topologies('H3N2F1', 'N', universal_replacers = {'dHex': 'Fuc'}) == result


def test_mz_to_structures():
    # a linkage-specific derivatization reads the sialic acid linkages off the mass: [M+H]+ of H5N4L2 after EEA
    result = mz_to_structures(composition_to_mass('H5N4L2', sialic_derivatization = 'EEA') + 1.007276, glycan_class = 'N', max_charge = 1, mass_tolerance = 0.02, sialic_derivatization = 'EEA')
    assert len(result) and all(glycan_to_composition(g, sialic_linkage = True) == {'Hex': 5, 'HexNAc': 4, 'Neu5Ac_a2-3': 2} for g in result.glycan)
    # Test single mass
    mz_values = [530]
    result = mz_to_structures(
        mz_values,
        glycan_class='O',
        max_charge=-2,
        mass_value='monoisotopic',
        mass_tolerance=0.5,
        modification="reduced"
    )
    assert isinstance(result, pd.DataFrame)
    # A single m/z may be passed bare
    assert mz_to_structures(530, glycan_class = 'O', modification = 'reduced').equals(result)
    # Verify returned structures match the mass
    for glycan in result['glycan']:
        mass = glycan_to_mass(glycan) + 1.0078
        assert abs(mass - mz_values[0]) < 0.5
    # Test multiple masses
    mz_values = [530, 675]
    abundances = pd.DataFrame({
        'mz': mz_values,
        'intensity': [100, 50]
    })
    result = mz_to_structures(
        mz_values,
        glycan_class='O',
        max_charge=-2,
        modification="reduced",
        filter_out={'Kdn'},
        abundances=abundances
    )
    assert len(result) > 0
    assert 'abundance' in result.columns
    # Test filtering
    result = mz_to_structures(
        mz_values,
        glycan_class='O',
        modification="reduced",
        filter_out={'Kdn', 'Neu5Ac'}
    )
    # Verify no structures contain Neu5Ac
    for glycan in result['glycan']:
        assert 'Neu5Ac' not in glycan


# Test the rescue_glycans decorator
def test_rescue_glycans():
    result = glycan_to_mass("Fuc(a1-2)Gal(b1-3)GalNAc") + 1.0078
    assert abs(result - 530) < 0.5
    result = glycan_to_mass("Fuc(a1-2Gal(b1-3)GalNAc") + 1.0078
    assert abs(result - 530) < 0.5
    result = glycan_to_mass("Fuca2Galb3GalNAc") + 1.0078
    assert abs(result - 530) < 0.5
    result = glycan_to_mass("Fuca2Galb3GalNac") + 1.0078
    assert abs(result - 530) < 0.5
    assert glycan_to_composition(glycan = "Fuca2Galb3GalNAc") == {'Hex': 1, 'HexNAc': 1, 'dHex': 1}
    # Only the glycan(s), which every decorated function takes first, are rescued, positionally or by name; any other string argument stays as given
    rescued = rescue_glycans(
        lambda glycans, edge_type: (glycans, edge_type) if all('(' in g for g in glycans) else 1 / 0)
    assert rescued(('Galb1-4GlcNAc',), 'monolink') == (['Gal(b1-4)GlcNAc'], 'monolink')
    assert rescued(glycans = ['Galb1-4GlcNAc'], edge_type = 'monolink') == (['Gal(b1-4)GlcNAc'], 'monolink')


# Test the rescue_compositions decorator
def test_rescue_compositions():
    result = composition_to_mass({'HexNAc': 1, 'Hex': 1, 'dHex': 1}) + 1.0078
    assert abs(result - 530) < 0.5
    result = composition_to_mass('Hex1HexNAc1Fuc1') + 1.0078
    assert abs(result - 530) < 0.5
    result = composition_to_mass('H1N1F1') + 1.0078
    assert abs(result - 530) < 0.5
    assert abs(composition_to_mass(dict_comp_in = 'H1N1F1') + 1.0078 - 530) < 0.5
    # Only the composition, which every decorated function takes first, is rescued; any other string argument stays as given
    rescued = rescue_compositions(lambda comp, label: f"{sorted(comp.items())}{label}")
    assert rescued('Hex1', 'Hex2') == "[('Hex', 1)]Hex2"
    with pytest.raises(AttributeError):  # '542' does not parse as a composition either, so the function's own error surfaces, not canonicalize_composition's
        rescued('542', 'Hex2')


# Test for get_random_glycan
@pytest.mark.parametrize("n,glycan_class,kingdom,expected_type", [
    (1, "all", "Animalia", str),
    (3, "N", "Animalia", list),
    (2, "O", "Bacteria", list),
    (1, "lipid", "Fungi", str),
])
def test_get_random_glycan(n, glycan_class, kingdom, expected_type):
    # A real (tiny) frame, so the Kingdom/glycan_type filtering in get_random_glycan actually runs
    mock_df = pd.DataFrame({"glycan": ["Glycan1", "Glycan2", "Glycan3", "Glycan4"],
                            "glycan_type": [glycan_class] * 4,
                            "Kingdom": [[kingdom]] * 4})
    with patch("glycowork.glycan_data.loader.df_glycan", mock_df):
        result = get_random_glycan(n, glycan_class, kingdom)
        assert isinstance(result, expected_type)
        # asserts the patch actually reached the function, rather than it sampling the real SugarBase
        assert set(result if n > 1 else [result]).issubset(set(mock_df.glycan))
        if n > 1:
            assert len(result) == n


def test_min_process_glycans():
    glycans = [
        "Neu5Ac(a2-3)Gal(b1-4)GlcNAc",
        "Gal(b1-4)[Fuc(a1-3)]GlcNAc"
    ]
    result = min_process_glycans(glycans)
    assert result[0] == ['Neu5Ac', 'a2-3', 'Gal', 'b1-4', 'GlcNAc']
    assert result[1] == ['Gal', 'b1-4', 'Fuc', 'a1-3', 'GlcNAc']
    assert min_process_glycans(glycans[0]) == [result[0]]  # a bare string counts as one glycan


def test_get_lib():
    glycans = ["Neu5Ac(a2-3)Gal(b1-4)GlcNAc"]
    lib = get_lib(glycans)
    assert 'Neu5Ac' in lib
    assert 'Gal' in lib
    assert 'GlcNAc' in lib
    assert 'a2-3' in lib
    assert 'b1-4' in lib
    assert "6S" in get_lib(["{6S}{Neu5Ac(a2-3)}Gal(b1-4)GlcNAc(b1-6)[Gal(b1-3)]GalNAc"])


def test_composition_database():
    comps, masses = composition_database(taxonomy = {'Class': 'Mammalia'})
    assert len(comps) == len(masses) > 100 and {'Hex': 5, 'HexNAc': 4} in comps
    assert all(c.get('HexNAc', 0) >= 2 for c in comps) and all(set(c) <= {'Hex', 'HexNAc', 'dHex', 'Neu5Ac', 'Neu5Gc'} for c in comps)
    assert np.isclose(masses[comps.index({'Hex': 5, 'HexNAc': 4})], 1622.5816, atol = 0.001)
    # What a search adds, once, as the core remnants that a glycopeptide search looks for
    more, _ = composition_database(taxonomy = {'Class': 'Mammalia'}, extra = [{'HexNAc': 1}, {'Hex': 5, 'HexNAc': 4}])
    assert {'HexNAc': 1} in more and len(more) == len(comps) + 1 and more.count({'Hex': 5, 'HexNAc': 4}) == 1
    assert len(composition_database()[0]) >= len(comps)


def test_expand_lib():
    existing_lib = {'Gal': 0, 'GlcNAc': 1, 'b1-4': 2}
    new_glycans = ["Neu5Ac(a2-3)Gal(b1-4)GlcNAc"]
    expanded = expand_lib(existing_lib, new_glycans)
    assert 'Neu5Ac' in expanded
    assert 'a2-3' in expanded
    assert expanded['Gal'] == 0  # Should keep original indices
    assert expanded['GlcNAc'] == 1


def test_get_possible_linkages():
    # Test exact match
    assert 'a1-3' in get_possible_linkages('a1-3')
    # Test wildcard
    result = get_possible_linkages('a?-3')
    assert 'a1-3' in result
    assert 'a2-3' in result
    # Test multiple wildcards
    result = get_possible_linkages('?1-?')
    assert 'a1-3' in result
    assert 'b1-4' in result
    # Test narrow linkage ambiguities
    result = get_possible_linkages("b1-3/4")
    assert 'b1-3' in result
    assert 'b1-4' in result
    assert 'b1-?' in result
    result = get_possible_linkages("?1-3/4")
    assert 'b1-3' in result
    result = get_possible_linkages("?1-2/4/6")
    assert '?1-2/6' in result
    result = get_possible_linkages("a1-2/4/6")
    assert 'a1-4/6' in result
    assert 'a1-4' in result
    assert 'a1-?' in result


def test_get_possible_monosaccharides():
    # Test Hex category
    hex_result = get_possible_monosaccharides('Hex')
    assert 'Glc' in hex_result
    assert 'Gal' in hex_result
    assert 'Man' in hex_result
    # Test HexNAc category
    hexnac_result = get_possible_monosaccharides('HexNAc')
    assert 'GlcNAc' in hexnac_result
    assert 'GalNAc' in hexnac_result
    # a class wildcard matches the rarer enantiomer of its members (L-Gal, D-Rha), and counts it in annotation, while a named residue does not
    assert 'L-Gal' in hex_result and 'D-Rha' in get_possible_monosaccharides('dHex')
    assert subgraph_isomorphism('L-Gal(a1-3)Gal', 'Hex(?1-?)Gal') and compare_glycans('Hex(?1-?)Gal', 'L-Gal(a1-3)Gal', subsumes = True)
    assert not subgraph_isomorphism('L-Gal(a1-3)Gal', 'Gal(?1-?)Gal') and not compare_glycans('Gal/Glc(?1-?)Gal', 'L-Gal(a1-3)Gal', subsumes = True)
    assert get_k_saccharides(['D-Rha(a1-3)Glc', 'dHex(a1-3)Glc'], size = 2, up_to = True)['dHex'].tolist() == [1, 1]
    assert get_k_saccharides(['QuiNAc(b1-3)Gal', 'Hex1dHexNAc1'], size = 2, up_to = True)['dHexNAc'].tolist() == [1, 1]
    # a class with a modification or as an alditol stands for its members modified alike, and a stated position has to agree
    assert subgraph_isomorphism('GlcN(b1-4)GlcNAc', 'HexN(?1-?)HexNAc') and subgraph_isomorphism('Man6P(a1-2)Man', 'HexOP(?1-?)Hex') and subgraph_isomorphism('Gal(b1-3)GlcNAc-ol', 'Hex(?1-?)HexNAc-ol')
    assert subgraph_isomorphism('IdoA2S(a1-4)GlcNAc6S', 'HexA2S(?1-?)HexNAcOS') and not subgraph_isomorphism('IdoA2S(a1-4)GlcNAc', 'HexA6S(?1-?)HexNAc') and not subgraph_isomorphism('Gal(b1-3)GlcNAc-ol', 'Hex(?1-?)HexNAc')
    glycan = 'Neu5Ac(a2-6)Gal(b1-4)GlcNAc6S(b1-2)Man6P(a1-3)[GlcN(a1-6)]Man(b1-4)GlcNAc'
    assert compare_glycans(structure_to_basic(glycan), glycan, subsumes = True) and compare_glycans(structure_to_basic(glycan + '-ol') + '-ol', glycan + '-ol', subsumes = True)


def test_de_wildcard_glycoletter():
    # Test linkage wildcard
    result = de_wildcard_glycoletter('?1-?')
    assert result in linkages
    result = de_wildcard_glycoletter('a1-3/4')
    assert result in linkages
    # Test monosaccharide wildcard
    result = de_wildcard_glycoletter('Hex')
    assert result in Hex
    # a class wildcard draws a common member, as the rare stereoisomers only count to it; alternatives draw any; a class with a modification stays
    assert {de_wildcard_glycoletter('Hex') for _ in range(200)} <= {'Glc', 'Gal', 'Man', 'Ins', 'Galf'} and de_wildcard_glycoletter('Tal/Gul') in {'Tal', 'Gul'}
    assert de_wildcard_glycoletter('HexN') in {'GlcN', 'GalN', 'ManN'} and de_wildcard_glycoletter('HexOP') == 'HexOP' and de_wildcard_glycoletter('Hex-ol') == 'Hex-ol'
    # Test quick return
    result = de_wildcard_glycoletter('Man')
    assert result == "Man"


def test_glycoct_to_iupac():
    glycoct = """RES
1b:x-dglc-HEX-1:5
2s:n-acetyl
3b:b-dglc-HEX-1:5
4s:n-acetyl
5b:b-dman-HEX-1:5
6b:a-dman-HEX-1:5
7b:x-dglc-HEX-1:5
8s:n-acetyl
9b:a-dman-HEX-1:5
10b:a-lgal-HEX-1:5|6:d
LIN
1:1d(2+1)2n
2:1o(4+1)3d
3:3d(2+1)4n
4:3o(4+1)5d
5:5o(3+1)6d
6:6o(-1+1)7d
7:7d(2+1)8n
8:5o(6+1)9d
9:1o(6+1)10d"""
    result = glycoct_to_iupac(glycoct)
    assert "Man" in result
    assert "GlcNAc" in result
    # ...and back: glycan_to_glycoct numbers residues depth-first from the reducing end, each followed by its substituents
    assert glycan_to_glycoct("Man(a1-3)[GlcNAc(b1-2)Man(a1-6)]Man(b1-4)GlcNAc(b1-4)[Fuc(a1-6)]GlcNAc") == """RES
1b:x-dglc-HEX-1:5
2s:n-acetyl
3b:b-dglc-HEX-1:5
4s:n-acetyl
5b:b-dman-HEX-1:5
6b:a-dman-HEX-1:5
7b:a-dman-HEX-1:5
8b:b-dglc-HEX-1:5
9s:n-acetyl
10b:a-lgal-HEX-1:5|6:d
LIN
1:1d(2+1)2n
2:1o(4+1)3d
3:3d(2+1)4n
4:3o(4+1)5d
5:5o(3+1)6d
6:5o(6+1)7d
7:7o(2+1)8d
8:8d(2+1)9n
9:1o(6+1)10d"""
    assert glycan_to_glycoct("Neu5Gc(a2-6)GalNAc-ol") == "RES\n1b:o-dgal-HEX-0:0|1:aldi\n2s:n-acetyl\n3b:a-dgro-dgal-NON-2:6|1:a|2:keto|3:d\n4s:n-glycolyl\nLIN\n1:1d(2+1)2n\n2:1o(6+2)3d\n3:3d(5+1)4n"
    assert glycan_to_glycoct("Gal") == "RES\n1b:x-dgal-HEX-1:5"
    for glycan in ["Neu5Ac(a2-3)Gal(b1-4)[Fuc(a1-3)]GlcNAc6S", "Kdn(a2-8)Neu5Ac9Ac(a2-3)Gal(b1-4)Glc", "IdoA2S(a1-4)GlcNS6S", "HexNAc(?1-?)Hex", "GlcN(b1-6)GlcN1P",
                   "Glc(a1-2)Fruf", "Kdo(a2-4)Kdo", "GlcNAcOS(b1-3)Gal1Me", "L-Gal(a1-2)D-Fuc", "Gal(b1-3)GalNAc-ol", "Xyl(b1-2)Man(b1-4)GlcNAc",
                   "Man(a1-2/3/6)Man(a1-3/6)[Man(a1-3/6)]Man(b1-4)GlcNAc(b1-4)GlcNAc",  # GlycoCT alternatives 3|6 and 2|3|6 are 3/6 and 2/3/6
                   "ManA(b1-4)L-Gul(a1-4)ManA", "Rib(b1-3)Rha(a1-2)Glc", "Gal(b1-3)TalNAc", "Glc(a1-3)L-GlcNAc(a1-4)Glc", "L-Qui(a1-3)GlcNAc", "Glc(a1-3)[Lyx(a1-6)]Glc", "QuiNAc(b1-3)Alt(a1-3)QuiNAc",
                   "Rha(a1-2)Rha-ol", "GalA(a1-4)GalA-ol", "ManNAcA(b1-3)D-FucNAc-ol", "Glc(a1-2)[Glc(a1-3)]Rib-ol(5-1)Rib-ol",  # alditols with further modifications, an inner alditol
                   "Neu4Ac5Ac(a2-3)Gal(b1-4)Glc-ol", "Neu1Me5Ac(a2-3)Gal(b1-4)Glc", "Kdn8Me(a2-3)Gal", "Kdn5Ac(a2-3)Gal", "GlcNAc(b1-4)GlcNGc", "Neu4Gc5Ac(a2-3)Gal(b1-4)Glc", "Glc3Gc4Gc(b1-6)Glc3Gc4Gc",
                   "Xyl(b1-4)All", "D-AllNAc(a1-4)GlcNAc"]:  # glycowork's All is L-allose (smiles.ENANTIOMER)  # Neu substituents in positional order, Kdn with O-substituents, an N-glycolyl off a sialic acid
        assert canonicalize_iupac(glycan_to_glycoct(glycan)) == glycan
    for glycan in ["{Fuc(a1-?)}Gal(b1-4)GlcNAc", "Neu(a2-3)Gal", "6dTal(a1-3)Glc", "GlcNAc6PCho(b1-2)Man", "GlcNAc1P(a1-6)Man", "GlcNAc(b1-6)Man6P"]:  # floating parts, sialic acids without N-substituent, residues and substituents without a GlycoCT spelling here, phosphodiesters
        with pytest.raises(ValueError):
            glycan_to_glycoct(glycan)
    # A connection whose linkage block sits further than the lookahead reaches must not inherit the previous connection's positions
    xml = '''<sugar version="1.0">
      <residues>
        <basetype id="1" anomer="b" superclass="hex" ringStart="1" ringEnd="5" name="b-dglc-HEX-1:5">
          <stemtype id="1" type="dglc" />
        </basetype>
        <basetype id="2" anomer="b" superclass="hex" ringStart="1" ringEnd="5" name="b-dgal-HEX-1:5">
          <stemtype id="1" type="dgal" />
        </basetype>
      </residues>
      <linkages>
        <connection id="1" parent="1" child="2">
          <linkage id="1" parentType="o" childType="d">
            <parent pos="4" />
            <child pos="1" />
          </linkage>
        </connection>
      </linkages>
    </sugar>'''
    assert glycoctxml_to_iupac(xml) == "Gal(b1-4)Glc"
    far = xml.replace('<linkage id="1"', '\n'.join(['      <!-- annotation -->'] * 12) + '\n      <linkage id="1"')
    assert glycoctxml_to_iupac(far) == "Gal(b1-4)Glc"
    fuc = xml.replace('name="b-dgal-HEX-1:5">', 'name="a-lgal-HEX-1:5|6:d">').replace('type="dgal" />', 'type="lgal" />\n          <modification type="d" pos_one="6" />').replace('<parent pos="4" />', '<parent pos="3" />\n            <parent pos="4" />')
    assert glycoctxml_to_iupac(fuc.replace('anomer="b" superclass="hex" ringStart="1" ringEnd="5" name="a-lgal', 'anomer="a" superclass="hex" ringStart="1" ringEnd="5" name="a-lgal')) == "Fuc(a1-3/4)Glc"  # modifications (6-deoxy) and alternative positions, as in GlycoCT condensed
    # A substituent keeps its position, as in GlycoCT condensed: Gal6S, not GalOS
    sulf = xml.replace('</residues>', '  <substituent id="3" name="sulfate" />\n      </residues>').replace('</linkages>', '  <connection id="2" parent="2" child="3">\n          <linkage id="2" parentType="o" childType="n">\n            <parent pos="6" />\n            <child pos="1" />\n          </linkage>\n        </connection>\n      </linkages>')
    assert glycoctxml_to_iupac(sulf) == "Gal6S(b1-4)Glc"


def test_wurcs_to_iupac():
    assert wurcs_to_iupac("WURCS=2.0/2,2,1/[AUd21122h_5*NCCO/3=O][a2112h-1b_1-5_2*NCC/3=O]/1-2/a4-b1") == "GalNAc(b1-4)Neu5Gc"  # G03467JD: an open-chain residue keeps its substituents after the ring part
    assert wurcs_to_iupac("WURCS=2.0/2,2,1/[AUd21122h_5*NCC/3=O][Aad21122h-2x_2-6_5*NCC/3=O]/1-2/a?-b2") == "Neu5Ac(?2-?)Neu5Ac"  # G01556OR
    with pytest.raises(ValueError, match = 'cyclic'):  # every residue is attached to another, so there is no reducing end
        wurcs_to_iupac("WURCS=2.0/1,2,2/[a2122h-1b_1-5]/1-1/a4-b1_b4-a1")
    with pytest.raises(ValueError, match = 'cyclic'):  # alpha-cyclodextrin
        wurcs_to_iupac("WURCS=2.0/1,6,6/[a2122h-1a_1-5]/1-1-1-1-1-1/a1-f4_a4-b1_b4-c1_c4-d1_d4-e1_e4-f1")
    assert wurcs_to_iupac("WURCS=2.0/2,2,2/[a2122h-1x_1-5_2*NCC/3=O][a2112h-1b_1-5]/1-2/a4-b1_a?|b?}*OPO/3O/3=O") == "{OP}Gal(b1-4)GlcNAc"  # G44100ZK: a substituent on alternative residues floats
    wurcs = "WURCS=2.0/6,10,9/[a2122h-1x_1-5_2*NCC/3=O][a2122h-1b_1-5_2*NCC/3=O][a1122h-1b_1-5][a1122h-1a_1-5][a2112h-1b_1-5][Aad21122h-2a_2-6_5*NCC/3=O]/1-2-3-4-2-5-6-4-2-5/a4-b1_b4-c1_c3-d1_c6-h1_d2-e1_e4-f1_f6-g2_h2-i1_i4-j1"
    result = wurcs_to_iupac(wurcs)
    assert "GlcNAc" in result
    assert "Man" in result
    assert "Gal" in result
    assert "Neu5Ac" in result
    # ...and back: glycan_to_wurcs orders residues and linkages as WURCSFramework does, so it writes GlyTouCan's own WURCS (here G01287FH, G04016KC, G50761UQ, G39277TV, G01031EZ, G08732ZV)
    for glycan, wurcs in [("Neu5Gc(a2-8)Neu5Gc(a2-6)[Gal(b1-3)]GalNAc-ol", "WURCS=2.0/3,4,3/[h2112h_2*NCC/3=O][a2112h-1b_1-5][Aad21122h-2a_2-6_5*NCCO/3=O]/1-2-3-3/a3-b1_a6-c2_c8-d2"),
                          ("Gal(b1-4)GlcNAc(b1-?)Gal(b1-3)GalNAc-ol", "WURCS=2.0/3,4,3/[h2112h_2*NCC/3=O][a2112h-1b_1-5][a2122h-1b_1-5_2*NCC/3=O]/1-2-3-2/a3-b1_c4-d1_b?-c1"),  # a linkage with an unknown position goes last
                          ("Rha(?1-?)Araf1P(?1-4)Rha(?1-?)Glc-ol", "WURCS=2.0/3,4,3/[h2122h][a2211m-1x_1-5][a211h-1x_1-4]/1-2-3-2/b4-c1*OPO*/3O/3=O_a?-b1_c?-d1"),  # a phosphodiester is one linkage
                          ("Galf(b1-2)Man(a1-5)Man-ol", "WURCS=2.0/3,3,2/[h1122h][a1122h-1a_1-5][a2112h-1b_1-4]/1-2-3/a5-b1_b2-c1"),
                          ("Neu5Ac(a2-6)Gal(b1-4)GlcNAc(b1-2)Man(a1-3/6)[Gal(b1-4)GlcNAc(b1-2)Man(a1-3/6)]Man(b1-4)GlcNAc(b1-4)[Fuc(a1-6)]GlcNAc-ol",
                           "WURCS=2.0/7,11,10/[h2122h_2*NCC/3=O][a2122h-1b_1-5_2*NCC/3=O][a1122h-1b_1-5][a1122h-1a_1-5][a2112h-1b_1-5][Aad21122h-2a_2-6_5*NCC/3=O][a1221m-1a_1-5]/1-2-3-4-2-5-6-4-2-5-7/a4-b1_a6-k1_b4-c1_d2-e1_e4-f1_f6-g2_h2-i1_i4-j1_d1-c3|c6_h1-c3|c6"),  # the larger branch first, alternatives after the defined linkages
                          ("Xyl(a1-6)Glc(b1-4)[Xyl(a1-6)]Glc(b1-4)[Fuc(a1-2)Gal(b1-2)Xyl(a1-6)]Glc(b1-4)Glc(b1-4)[Xyl(b1-2)][Xyl(a1-6)]Glc(b1-4)[Xyl(a1-6)]Glc(b1-4)[Fuc(a1-2)Gal(b1-2)Xyl(a1-6)]Glc(b1-4)Glc-ol",
                           "WURCS=2.0/6,19,18/[h2122h][a2122h-1b_1-5][a212h-1b_1-5][a212h-1a_1-5][a2112h-1b_1-5][a1221m-1a_1-5]/1-2-2-2-3-2-2-2-2-4-4-4-5-6-4-4-4-5-6/a4-b1_b4-c1_b6-q1_c4-d1_c6-p1_d2-e1_d4-f1_d6-o1_f4-g1_g4-h1_g6-l1_h4-i1_h6-k1_i6-j1_l2-m1_m2-n1_q2-r1_r2-s1")]:
        assert glycan_to_wurcs(glycan) == wurcs
    assert glycan_to_wurcs("Gal") == "WURCS=2.0/1,1,0/[a2112h-1x_1-5]/1/"
    assert glycan_to_wurcs('Gal4Pyr6Pyr(b1-4)Glc') == 'WURCS=2.0/2,2,1/[a2122h-1x_1-5][a2112h-1b_1-5_4-6*OC^XO*/3CO/6=O/3C]/1-2/a4-b1'  # the 4,6-pyruvate ketal bridges two carbons
    with pytest.raises(ValueError, match = 'not a linkage that glycan_to_wurcs can write'):
        glycan_to_wurcs('Gal(b1-z)GlcNAc')
    # skeletons without a token of their own are read from their aldose (an alditol) or their pyranose (a furanose)
    assert [wurcs_to_iupac(glycan_to_wurcs(g)) for g in ('Ido-ol', 'Talf(b1-3)Gal')] == ['Ido-ol', 'Talf(b1-3)Gal']
    assert [wurcs_to_iupac(glycan_to_wurcs(g)) for g in ('Xyl(b1-4)All', 'Allf(b1-3)Gal', 'Gul-ol')] == ['Xyl(b1-4)All', 'Allf(b1-3)Gal', 'Gul-ol']  # a default enantiomer goes unstated, as in canonicalize_iupac
    for glycan in ["Neu5Ac(a2-3)Gal(b1-4)[Fuc(a1-3)]GlcNAc6S", "IdoA2S(a1-4)GlcNS6S", "Kdo(a2-4)Kdo", "Glc(a1-2)Fruf", "L-Gal(a1-2)D-Fuc", "Neu5Ac9Ac(a2-3)Gal(b1-4)Glc", "GlcNAc1P(a1-6)Man", "Glc1Me",
                   "Man(a1-2/3/6)Man(a1-3/6)[Man(a1-3/6)]Man(b1-4)GlcNAc(b1-4)GlcNAc", "Kdn(a2-8)Neu5Ac(a2-3)Gal(b1-4)Glc", "LDManHep(a1-3)LDManHep(a1-5)[Kdo(a2-4)]Kdo", "MurNAc(b1-4)GlcNAc",
                   "Xyl(b1-4)All", "Glc(a1-3)[Lyx(a1-6)]Glc", "D-AllNAc(a1-4)GlcNAc", "L-Lyx(a1-4)Rha", "D-FucNAc4N(b1-3)Glc", "GlcNA(b1-4)GlcNAc", "Pse5Ac7Fo(a2-3)Gal", "Fruf6N(b2-1)Glc",
                   "GlcNAcOPCho(b1-2)Man", "LDManHepOPEtN(a1-3)LDManHep", "Gal(b1-4)Glc3S-ol", "Glc(a1-2)[Glc(a1-3)]Rib5P-ol(5-1)Rib-ol", "Glc(a1-6)1,5-Anhydro-Glc-ol", "Man4Ac(b1-4)Ery-ol",
                   "GlcN(b1-6)Man(a1-5)2,7-Anhydro-Kdo", "GlcA(b1-4)2,5-Anhydro-Man-ol", "6dIdo(a1-3)Glc", "Glc(a1-4)" * 119 + "Glc",  # 120 residues, so that indices run past Z to aa, ab, ... and past aZ to ba
                   "Araf(b1-5)Dha", "Leg5Ac7Ac(a2-3)Gal", "8eLeg5Ac7Ac(a2-3)Gal", "Ko(a2-4)Kdo", "Gal(b1-4)D-4dAraHex", "D-6dManHep(a1-3)Glc", "Glc(b1-4)Glc-onic", "Glc(a1-6)ManN-onic"]:  # backbones read off smiles.py's templates, also where wurcs_tokens.json has no entry
        assert canonicalize_iupac(glycan_to_wurcs(glycan)) == glycan
    assert glycan_to_wurcs("GlcAN(b1-4)GalNAc") == glycan_to_wurcs("GlcA6N(b1-4)GalNAc")  # an amine right after A is the uronamide
    assert glycan_to_wurcs("Glc(a1-3)2,5-Anhydro-Man") == "WURCS=2.0/2,2,1/[a1122h-1x_1-?_2-5][a2122h-1a_1-5]/1-2/a3-b1"  # a bridge to the ring-closing carbon leaves the ring open, as GlyTouCan writes 2,5-anhydromannose
    assert glycan_to_wurcs("QuiNAc(b1-2)1dEry-ol") == "WURCS=2.0/2,2,1/[h11m][a2122m-1b_1-5_2*NCC/3=O]/1-2/a3-b1"  # an alditol is numbered from the end with the lower backbone score, so 1-deoxy-D-erythritol is 4-deoxy-L-erythritol
    assert canonicalize_iupac(glycan_to_wurcs("Gal(b1-4)L-Glc-ol")) == "Gal(b1-3)Gul-ol"  # L-glucitol is D-gulitol
    assert glycan_to_wurcs("Xyl(b1-4)Xyl(b1-4)Xyl(b1-4)Xyl(b1-4)Xyl-onic") == "WURCS=2.0/2,5,4/[A212h][a212h-1b_1-5]/1-2-2-2-2/a4-b1_b4-c1_c4-d1_d4-e1"  # an aldonic acid is open, as in GlyTouCan
    assert "[a12d2h-1b_1-5]" in glycan_to_wurcs("Gal(b1-3)D-4dAraHex(b1-4)Glc")  # the three centres of arabino sit on C2, C3, and C5 around the 4-deoxy position
    for glycan in ["{Fuc(a1-?)}Gal(b1-4)GlcNAc", "Gal(b1-4)Glc1Cer", "Gal(b1-3)Gal1,4lactone", "Sia(a2-3)Gal", "Gal(b1-3)Gal4CMe", "Glc(b1-4)Ins"]:  # floating parts, aglycones, lactones, wildcards, C-substituents, and cyclitols are refused
        with pytest.raises(ValueError):
            glycan_to_wurcs(glycan)
    with pytest.raises(ValueError, match = "two modifications on position 3"):
        glycan_to_wurcs("Gal3S3Me(b1-4)GlcNAc")
    # a phosphodiester written on its acceptor is the same LIN as written on its donor
    assert glycan_to_wurcs("GlcNAc(b1-6)Man6P") == glycan_to_wurcs("GlcNAc1P(b1-6)Man") == "WURCS=2.0/2,2,1/[a1122h-1x_1-5][a2122h-1b_1-5_2*NCC/3=O]/1-2/a6-b1*OPO*/3O/3=O"
    with pytest.raises(ValueError, match = "substituent 'OCCCCCCCC' is not supported"):  # a floating substituent outside _WURCS_MOD
        wurcs_to_iupac("WURCS=2.0/2,2,2/[a2122h-1b_1-5][a2112h-1b_1-5]/1-2/a4-b1_a?|b?}*OCCCCCCCC")


def test_ethanolamine_substituent():
    # EtN is ethanolamine (2-aminoethyl), as in df_glycan's Man1EtN and GlcNAc1EtN, not an ethyl group plus an amine on C2 (GlcN1Et), which weighs 16 Da less
    assert glycan_to_smiles('Glc1EtN') == 'NCCOC1O[C@H](CO)[C@@H](O)[C@H](O)[C@H]1O'
    assert glycan_to_smiles('Gal6EtN') == 'OC1O[C@H](COCCN)[C@H](O)[C@H](O)[C@H]1O'
    assert abs(glycan_to_mass('Glc1EtN') - 223.1056) < 0.001  # C8H17NO6
    for glycan in ['Gal6EtN', 'Man(b1-2)Man1EtN']:
        assert smiles_to_iupac(glycan_to_smiles(glycan)) == glycan
    assert glycan_to_wurcs('Man1EtN') == 'WURCS=2.0/1,1,0/[a1122h-1x_1-5_1*OCCN]/1/'
    for glycan in ['Man1EtN', 'Man2PEtN(b1-2)Man(b1-2)Man1EtN']:  # a df_glycan glycan
        assert wurcs_to_iupac(glycan_to_wurcs(glycan)) == glycan
    assert glycan_to_smiles('Man6PEtN') == 'OC1O[C@H](COP(=O)(O)OCCN)[C@@H](O)[C@H](O)[C@@H]1O'  # phosphoethanolamine stays as it was
    # on a uronic acid's carboxyl, EtN is the N-(2-hydroxyethyl)amide: GlcA6EtN(b1-4)Glc is C14H25NO12, with 9 methyls (the amide's N-H and the hydroxyethyl's OH among them) or 8 acetyls (the amide's N-H spared)
    assert glycan_to_smiles('GlcA6EtN') == 'OC1O[C@H](C(=O)NCCO)[C@@H](O)[C@H](O)[C@H]1O'
    assert get_formula('GlcA6EtN(b1-4)Glc') == 'C14H25NO12' and abs(glycan_to_mass('GlcA6EtN(b1-4)Glc') - calculate_adduct_mass('C14H25NO12')) < 1e-5
    assert get_formula('GlcA6EtN(b1-4)Glc', sample_prep = 'permethylated') == 'C23H43NO12' and get_formula('GlcA6EtN(b1-4)Glc', sample_prep = 'peracetylated') == 'C30H41NO20'
    assert abs(glycan_to_mass('GlcA6EtN(b1-4)Glc', sample_prep = 'permethylated') - calculate_adduct_mass('C23H43NO12')) < 1e-5
    assert abs(glycan_to_mass('Ribf(b1-5)GalfNAc(b1-4)GlcA6EtN(a1-2)Ribf') - calculate_adduct_mass('C26H44N2O20')) < 1e-5  # a df_glycan glycan
    assert glycan_to_wurcs('GlcA6EtN(b1-4)Glc') == 'WURCS=2.0/2,2,1/[a2122h-1x_1-5][a2122A-1b_1-5_6*NCCO]/1-2/a4-b1'  # the amide in WURCS too, not the ester 6*OCCN
    for glycan in ['GlcA6EtN(b1-4)Glc', 'Ribf(b1-5)GalfNAc(b1-4)GlcA6EtN(a1-2)Ribf']:
        assert smiles_to_iupac(glycan_to_smiles(glycan), strict = True) == glycan and wurcs_to_iupac(glycan_to_wurcs(glycan)) == glycan


def test_serinol_amide():
    # GroN on a uronic acid's carboxyl is its amide of serinol (2-amino-2-deoxyglycerol), as in the C. jejuni HS:2 capsule (GlcA6GroN), also written without its position (GalAGroN), not a uronamide with a glyceryl ether
    assert glycan_to_smiles('GlcA6GroN') == glycan_to_smiles('GlcAGroN') == 'OC1O[C@H](C(=O)NC(CO)CO)[C@@H](O)[C@H](O)[C@H]1O'
    # GlcA6GroN(b1-4)Glc is C15H27NO13, with 10 methyls (the amide's N-H and serinol's two OH among them) or 9 acetyls (the amide's N-H spared)
    assert get_formula('GlcA6GroN(b1-4)Glc') == 'C15H27NO13' and abs(glycan_to_mass('GlcA6GroN(b1-4)Glc') - calculate_adduct_mass('C15H27NO13')) < 1e-5
    assert get_formula('GlcA6GroN(b1-4)Glc', sample_prep = 'permethylated') == 'C25H47NO13' and get_formula('GlcAGroN(b1-4)Glc', sample_prep = 'peracetylated') == 'C33H45NO22'
    assert glycan_to_wurcs('GlcA6GroN(b1-4)Glc') == glycan_to_wurcs('GlcAGroN(b1-4)Glc') == 'WURCS=2.0/2,2,1/[a2122h-1x_1-5][a2122A-1b_1-5_6*NCCO/3CO]/1-2/a4-b1'
    for glycan in ['GlcA6GroN(b1-4)Glc', 'Ribf(b1-5)GalfNAc(b1-4)GlcA6GroN(a1-2)Ribf', 'GalAGroN(b1-3)QuiNAc(b1-4)Sed']:  # df_glycan glycans; lib spells serinol's amide on GalA without its position
        assert smiles_to_iupac(glycan_to_smiles(glycan), strict = True) == glycan
    assert wurcs_to_iupac(glycan_to_wurcs('Ribf(b1-5)GalfNAc(b1-4)GlcA6GroN(a1-2)Ribf')) == 'Ribf(b1-5)GalfNAc(b1-4)GlcA6GroN(a1-2)Ribf'
    with pytest.raises(GlycanSMILESError):  # only a carboxyl can carry it
        glycan_to_smiles('GalGroN')
    # canonicalize_iupac keeps a numbered EtN, GroN, GroA, or NLac whole outside lib, where it made GalN6Et of Gal6EtN, GalAN6Gro of GalA6GroN, RhaA2Gro of Rha2GroA, and QuiNAcLac4N of QuiNAc4NLac, as wurcs_to_iupac reads GalAGroN
    for glycan in ['Gal6EtN(b1-4)Glc', 'GalNAc6EtN', 'GalA6GroN(b1-3)GalNAc', 'Rha2GroA(a1-4)Glc', 'GlcA2GroA', 'Gal1GroA(a1-6)Glc', 'QuiNAc4NLac']:
        assert canonicalize_iupac(glycan) == glycan
    assert canonicalize_iupac('Rha3Ac2GroA') == 'Rha2GroA3Ac'  # sorted by position, like any other group
    # a reducing end outside lib that ends in a substituent keeps its last letter, which an anomer written there (GlcNAcb) loses; it made QuiH4N of Qui4NHb and Rha2Al of Rha2Ala
    for glycan in ['Gal(b1-3)Qui4NHb', 'Gal(b1-4)Rha2Ala', 'Rha3Hb']:
        assert canonicalize_iupac(glycan) == glycan
    assert canonicalize_iupac('Gal(b1-3)GlcNAcb') == 'Gal(b1-3)GlcNAc' and canonicalize_iupac('aDGalp(1-3)[lR3HOBut(1-4)]aDQuip4N') == 'Gal(a1-3)Qui4NHb'
    assert canonicalize_iupac(glycan_to_wurcs('GalAGroN(b1-3)QuiNAc(b1-4)Sed')) == 'GalA6GroN(b1-3)QuiNAc(b1-4)Sed'


def test_wurcs_deoxy_uronic_acid():
    # a uronic acid whose skeleton only the backbone table knows, such as 2-deoxy-D-arabino-hexuronic acid (ad122A), was read as a HexA of unknown stereochemistry
    assert glycan_to_wurcs('Glc(b1-4)D-2dAraHexA(b1-4)Glc') == 'WURCS=2.0/3,3,2/[a2122h-1x_1-5][ad122A-1b_1-5][a2122h-1b_1-5]/1-2-3/a4-b1_b4-c1'
    for glycan in ['Glc(b1-4)D-2dAraHexA(b1-4)Glc', 'D-2dAraHexA', 'L-2dAraHexA(a1-3)Glc', 'D-2dAraHexA4Me(b1-4)Glc', 'GlcA(b1-3)GlcNAc(b1-3)D-Ara-aric']:
        assert wurcs_to_iupac(glycan_to_wurcs(glycan)) == glycan
    assert wurcs_to_iupac('WURCS=2.0/1,1,0/[a21FFA-1x_1-5]/1/') == 'HexA'  # a truly unknown stereochemistry stays HexA
    assert wurcs_to_iupac('WURCS=2.0/1,1,0/[axxxxA-1x_1-4]/1/') == 'HexfA'  # as does an unknown configuration


def test_wurcs_l_arabinitol_round_trip():
    # glycan_to_wurcs numbers L-arabinitol from C5 (h221h), so wurcs_to_iupac has to number it back from C1 to keep the name Ara-ol
    assert glycan_to_wurcs("Man(b1-5)Ara-ol") == "WURCS=2.0/2,2,1/[h221h][a1122h-1b_1-5]/1-2/a1-b1"
    for glycan in ["Man(b1-5)Ara-ol", "Rha(a1-2)Ara-ol", "Man4Ac6Ac(b1-5)Ara-ol", "Man3S(b1-5)Ara2Ac-ol", "Man(b1-3)Ara5P-ol", "Gal(b1-3)Ara-ol", "Gal(b1-1)Ara-ol"]:
        assert canonicalize_iupac(glycan_to_wurcs(glycan)) == glycan
    assert wurcs_to_iupac("WURCS=2.0/3,3,2/[a2112h-1x_1-5][h221h][a2112h-1b_1-5]/1-2-3/a1-b5_b1-c1") == "Gal(b1-5)Ara-ol(1-1)Gal"  # both ends of the chain
    assert canonicalize_iupac(glycan_to_wurcs("Man(b1-5)D-Ara-ol")) == "Man(b1-5)D-Ara-ol"  # D-arabinitol keeps its numbering


def test_wurcs_1_5_anhydro_glcnac_ol_round_trip():
    # h2122h_1-5 is 1,5-anhydro-D-glucitol: C1 is a CH2 inside the ring, so the 1-5 bridge is an anhydro bridge, not a reducing ring, and must not be dropped
    assert glycan_to_wurcs("GlcNAc(b1-4)1,5-Anhydro-GlcNAc-ol") == "WURCS=2.0/2,2,1/[h2122h_1-5_2*NCC/3=O][a2122h-1b_1-5_2*NCC/3=O]/1-2/a4-b1"
    assert wurcs_to_iupac("WURCS=2.0/2,2,1/[h2122h_1-5_2*NCC/3=O][a2122h-1b_1-5_2*NCC/3=O]/1-2/a4-b1") == "GlcNAc(b1-4)1,5-Anhydro-GlcNAc-ol"
    for glycan in ["Man(a1-3)[Man(a1-6)]Man(b1-4)GlcNAc(b1-4)1,5-Anhydro-GlcNAc-ol", "GlcNAc(b1-4)[Fuc(b1-6)]1,5-Anhydro-GlcNAc-ol"]:  # df_glycan glycans
        assert compare_glycans(wurcs_to_iupac(glycan_to_wurcs(glycan)), glycan)
    assert wurcs_to_iupac("WURCS=2.0/1,1,0/[h2122h_2*NCC/3=O]/1/") == "GlcNAc-ol"  # the plain alditol, without the bridge, stays as it is


def test_wurcs_d_fucose_derivatives():
    # a2112m is 6-deoxy-D-galactose, which glycowork calls D-Fuc, also when it is acetylated or its ring size is unknown
    assert wurcs_to_iupac("WURCS=2.0/1,1,0/[a2112m-1x_1-5_4*OCC/3=O]/1/") == "D-Fuc4Ac"
    assert wurcs_to_iupac("WURCS=2.0/1,1,0/[a2112m-1x_1-5_2*NCC/3=O_4*OCC/3=O]/1/") == "D-FucNAc4Ac"
    assert wurcs_to_iupac("WURCS=2.0/1,1,0/[a2112m-1x_1-?_2*NCC/3=O]/1/") == "D-FucNAc"
    for glycan in ["Xyl(b1-4)Rha(a1-2)D-Fuc4Ac", "Pse5Ac7Fo(a2-3)D-FucNAc4Ac(b1-4)Xyl"]:  # df_glycan glycans
        assert wurcs_to_iupac(glycan_to_wurcs(glycan)) == glycan
    assert glytoucan_to_glycan("G65356JB") == "Xyl(b1-4)Rha(a1-2)D-Fuc4Ac"  # glytoucan_ids.json.xz uses the same names
    assert glytoucan_to_glycan("G23648JT") == "Pse5Ac7Fo(?2-?)D-FucNAc4Ac(?1-?)Xyl"


def test_wurcs_ethyl():
    # an ethyl group is *OCC, its oxygen bearing the first of two chained carbons; glycan_to_wurcs wrote *OC/2C, an oxygen bearing two carbons, which GlyCosmos reads as two methyls (Gal3DiMe)
    assert glycan_to_wurcs('Gal3Et(b1-4)Glc') == 'WURCS=2.0/2,2,1/[a2122h-1x_1-5][a2112h-1b_1-5_3*OCC]/1-2/a4-b1'
    assert glycan_to_wurcs('Neu5Ac1Et(a2-3)Gal(b1-4)Glc') == 'WURCS=2.0/3,3,2/[a2122h-1x_1-5][a2112h-1b_1-5][Aad21122h-2a_2-6_1*OCC_5*NCC/3=O]/1-2-3/a4-b1_b3-c2'  # the ethyl ester of a sialic acid
    for glycan in ['Gal3Et(b1-4)Glc', 'Glc1Et', 'Neu5Ac1Et(a2-3)Gal(b1-4)Glc', 'IdoA2S3Et(a1-4)GlcNS6S', 'Man1Me2Et', 'Gal2Et3S4S6Et(b1-3)Gal']:
        assert wurcs_to_iupac(glycan_to_wurcs(glycan)) == glycan
    assert wurcs_to_iupac('WURCS=2.0/2,2,1/[a2122h-1b_1-5][a2112h-1b_1-5_3*OC/2C]/1-2/a4-b1') == 'Gal3Et(b1-4)Glc'  # GlyTouCan's G58755BP, and WURCS glycowork wrote before, still read as the ethyl


def test_oxford_to_iupac():
    # Test basic N-glycan
    assert "GlcNAc" in oxford_to_iupac("M3")
    # Test complex glycan
    complex_result = oxford_to_iupac("FA2G2")
    assert "Gal" in complex_result
    assert "GlcNAc" in complex_result
    assert "Fuc" in complex_result
    assert canonicalize_iupac("F(3)A2G2").endswith("GlcNAc(b1-4)[Fuc(a1-3)]GlcNAc") and canonicalize_iupac("F(6)XA2").endswith("[Fuc(a1-6)]GlcNAc")  # a stated core fucose linkage wins
    # An antennary residue goes onto a LacDiNAc antenna when there is no Gal to hang it off
    assert "GalNAc(b1-4)[Fuc(a1-3/4)]GlcNAc" in oxford_to_iupac("A2LacDiNAcF1")
    # ...and without any antenna to attach to, this was never an Oxford string
    with pytest.raises(ValueError):
        oxford_to_iupac("A2F1")
    # ManXGlcNAc2 is the same high-mannose shorthand as MX
    assert oxford_to_iupac("Man9GlcNAc2") == oxford_to_iupac("M9")
    # Oxford only writes M for high-mannose and hybrid glycans, so an antenna makes a hybrid, sialylated or not
    assert oxford_to_iupac("M5A1G1") == "Gal(b1-3/4)GlcNAc(b1-2)Man(a1-3)[Man(a1-3)[Man(a1-6)]Man(a1-6)]Man(b1-4)GlcNAc(b1-4)GlcNAc"
    assert oxford_to_iupac("A2G2GalNAc1").startswith("GalNAc(?1-?)Gal(b1-3/4)")
    # a bisecting GlcNAc and a core xylose both stay on the core Man
    assert oxford_to_iupac("XA2B") == "GlcNAc(b1-2)Man(a1-3)[GlcNAc(b1-2)Man(a1-6)][Xyl(b1-2)][GlcNAc(b1-4)]Man(b1-4)GlcNAc(b1-4)GlcNAc"
    assert "[Xyl(b1-2)][GlcNAc(b1-4)]" in oxford_to_iupac("F(3)XA1BG1S1")
    # ...and back: glycan_to_oxford names what oxford_to_iupac reads, with sialic linkages only when all are known
    for name in ["M3", "FM3", "M5", "M9", "F(3)XA2", "A1", "A2G1", "FA2G2S2", "FA2BG2S(6)2", "A2G2S(3,6)2", "FA3G3S(3,3,6)3", "A4G4S4",
                 "M5A1G1S1", "FA2F1G2S1", "A2G2Ga2", "FA2G2S(6)1Sg(3)1", "A2G2S(3,8)2"]:
        assert glycan_to_oxford(oxford_to_iupac(name)) == name
    assert glycan_to_oxford("Neu5Ac(a2-6)Gal(b1-4)GlcNAc(b1-2)Man(a1-3)[Neu5Ac(a2-3)Gal(b1-4)GlcNAc(b1-2)Man(a1-6)]Man(b1-4)GlcNAc(b1-4)[Fuc(a1-6)]GlcNAc") == "FA2G2S(3,6)2"
    assert glycan_to_oxford("{Neu5Ac(a2-?)}Gal(b1-4)GlcNAc(b1-2)Man(a1-3)[Gal(b1-4)GlcNAc(b1-2)Man(a1-6)]Man(b1-4)GlcNAc(b1-4)[Fuc(a1-6)]GlcNAc") == "FA2G2S1"
    assert glycan_to_oxford("Man(a1-3)[Man(a1-6)]Man(b1-4)GlcNAc(b1-4)[Fuc(a1-3)]GlcNAc") == "F(3)M3"
    for glycan in ["Gal(b1-4)GlcNAc",  # no N-glycan core
                   "GalNAc(b1-4)GlcNAc(b1-2)Man(a1-3)[Man(a1-6)]Man(b1-4)GlcNAc(b1-4)GlcNAc",  # no Oxford letter for GalNAc
                   "Fuc(a1-2)Gal(b1-4)GlcNAc(b1-2)Man(a1-3)[Man(a1-6)]Man(b1-4)GlcNAc(b1-4)GlcNAc",  # Fuc on Gal
                   "Man(a1-6)Man(b1-4)GlcNAc(b1-4)GlcNAc",  # truncated core, read back as M3
                   "Gal(b1-4)GlcNAc(b1-3)Gal(b1-4)GlcNAc(b1-2)Man(a1-3)[Man(a1-6)]Man(b1-4)GlcNAc(b1-4)GlcNAc"]:  # LacNAc repeat
        with pytest.raises(ValueError):
            glycan_to_oxford(glycan)


def test_canonicalize_composition():
    # A glycan sequence is read as its composition; as residue tokens it became {'Galb': 1, '-': 4, 'GlcNAc': 1}
    assert canonicalize_composition("Gal(b1-4)GlcNAc") == {'Hex': 1, 'HexNAc': 1}
    assert canonicalize_composition("Neu5Ac(a2-3)Gal(b1-4)[Fuc(a1-3)]GlcNAc", as_string = True) == "H1N1F1A1"
    assert canonicalize_composition(canonicalize_composition({'Hex': 2, 'Neu5Ac': 1, '+N3': 1, '-H': 1}, as_string = True)) == {'Hex': 2, 'Neu5Ac': 1, '+N3': 1, '-H': 1}
    for c in ['H5N4+42', 'HexNAc(4)Hex(5)-18', 'HexNAc(4)Hex(5)[+225.06]']:
        with pytest.raises(ValueError, match = 'mass delta'):
            canonicalize_composition(c)
    assert composition_to_mass("Gal(b1-4)GlcNAc") == glycan_to_mass("Gal(b1-4)GlcNAc")
    # Test H5N4F1A2 format
    result = canonicalize_composition("H5N4F1A2")
    assert result["Hex"] == 5
    assert result["HexNAc"] == 4
    assert result["dHex"] == 1
    assert result["Neu5Ac"] == 2
    # Test Hex5HexNAc4Fuc1Neu5Ac2 format
    result = canonicalize_composition("Hex5HexNAc4Fuc1Neu5Ac2")
    assert result["Hex"] == 5
    assert result["HexNAc"] == 4
    assert result["dHex"] == 1
    assert result["Neu5Ac"] == 2
    result = canonicalize_composition("H8N2H1")
    assert result["Hex"] == 9
    # Test 9_2_0_0 format
    result = canonicalize_composition("9_2_0_0")
    assert result["Hex"] == 9
    assert result["HexNAc"] == 2
    result = canonicalize_composition("9200")
    assert result["Hex"] == 9
    assert result["HexNAc"] == 2
    result = canonicalize_composition("9 2 0 0")
    assert result["Hex"] == 9
    assert result["HexNAc"] == 2
    result = canonicalize_composition("9 2 0 1 0")
    assert result["Hex"] == 9
    assert result["HexNAc"] == 2
    assert result["Neu5Gc"] == 1
    result = canonicalize_composition("H2N2S1Sulf1")
    assert result["S"] == 1
    assert result["Neu5Ac"] == 1
    result = canonicalize_composition("H2N2S1Sul1")
    assert result["S"] == 1
    assert result["Neu5Ac"] == 1
    # Test canonical string output, in fixed residue order regardless of input order/format
    assert canonicalize_composition("H5N4F1A2", as_string = True) == "H5N4F1A2"
    assert canonicalize_composition("Hex5HexNAc4Fuc1Neu5Ac2", as_string = True) == "H5N4F1A2"
    assert canonicalize_composition("N2H1F3A1", as_string = True) == "H1N2F3A1"
    assert canonicalize_composition("9_2_0_0", as_string = True) == "H9N2"
    assert canonicalize_composition("9 2 0 1 0", as_string = True) == "H9N2G1"
    # Sulfate stays S, sialic acid becomes A, and residues without a single-letter code keep their name
    assert canonicalize_composition("H2N2S1Sulf1", as_string = True) == "H2N2A1S1"
    assert canonicalize_composition("Hex3HexNAc2Pent1", as_string = True) == "H3N2Pen1"
    # Named residues count as their base residue, and MS software substituent names map onto the keys used downstream
    assert canonicalize_composition("Glc3Man9GlcNAc2") == {'Hex': 12, 'HexNAc': 2}
    assert canonicalize_composition("HexNAc(4)Hex(5)NeuAc(2)Sulfo(1)Phospho(1)KDN(1)", as_string = True) == "H5N4A2S1P1Kdn1"
    assert canonicalize_composition("H2N2S1Sulfo1", as_string = True) == "H2N2A1S1"
    # Zero counts are dropped and the string parses back to the same dictionary
    assert canonicalize_composition("Hex5HexNAc4Fuc0", as_string = True) == "H5N4"
    assert canonicalize_composition(canonicalize_composition("Hex5HexNAc4Fuc1Neu5Ac2", as_string = True)) == canonicalize_composition("Hex5HexNAc4Fuc1Neu5Ac2")
    # MS software formats: MSFragger-Glyco mass suffix, FragPipe Residue-Count, GlycReSoft braces with a glypy substituent
    assert canonicalize_composition("HexNAc(4)Hex(5)NeuAc(2) % 2204.7724") == {'HexNAc': 4, 'Hex': 5, 'Neu5Ac': 2}
    assert canonicalize_composition("HexNAc-4_Hex-5_NeuAc-2_Fuc-1", as_string = True) == "H5N4F1A2"
    assert canonicalize_composition("{Fuc:1; Hex:5; HexNAc:4; Neu5Ac:2}", as_string = True) == "H5N4F1A2"
    assert canonicalize_composition("{Hex:5; HexNAc:4; @sulfate:1}", as_string = True) == "H5N4S1"
    assert canonicalize_composition("5,4,2,1", as_string = True) == "H5N4F1A2"
    # Zero counts never become keys, and a residue without a count occurs once
    assert canonicalize_composition("HexNAc(2)Hex(3)Fuc(0)NeuAc(0)") == {'HexNAc': 2, 'Hex': 3}
    assert canonicalize_composition("Hex5HexNAc4Fuc") == {'Hex': 5, 'HexNAc': 4, 'dHex': 1}
    # Formula keys of a glycan_to_composition dict stay whole instead of being re-read as residues
    assert canonicalize_composition({'Hex': 1, 'HexNAc': 1, '+N3': 1, '-OH': 1}) == {'Hex': 1, 'HexNAc': 1, '+N3': 1, '-OH': 1}
    # A whole glycoproteomics label is rejected instead of being read as 533352 phosphates
    with pytest.raises(ValueError, match = "composition part"):
        canonicalize_composition("P00533_352_H5N2")
    # strict = True only lets glycowork composition components (and formula keys) through, e.g., to tell glycans from peptide modifications
    for bad in ('Oxidation', 'Deamidated', 'IgGI1H5N4F1', 'Gal(b1-3)GalNAc', 'Hex5HexNAc4Acetate1'):
        assert canonicalize_composition(bad)  # the default still parses any word as a residue
        with pytest.raises(ValueError, match = 'glycowork mass'):
            canonicalize_composition(bad, strict = True)
    assert canonicalize_composition('HexNAc(4)Hex(5)Fuc(1)', strict = True) == {'HexNAc': 4, 'Hex': 5, 'dHex': 1}
    assert canonicalize_composition('Phospho', strict = True) == {'P': 1}
    assert canonicalize_composition('H5N4F1E1L1', as_string = True, strict = True) == 'H5N4F1E1L1'
    assert 'Xyzq' in canonicalize_composition('Gal(b1-4)Xyzq')  # a sequence glycan_to_composition cannot read is left to the residue reader
    assert canonicalize_composition({'Hex': 1, 'PCho': 1, '+N3': 1, '-H2O': 1}, strict = True) == {'Hex': 1, 'PCho': 1, '+N3': 1, '-H2O': 1}
    with pytest.raises(ValueError, match = 'exactly four digits'):  # one digit per residue is only unambiguous for Hex/HexNAc/Neu5Ac/dHex
        canonicalize_composition('542')
    with pytest.raises(ValueError, match = 'four or five fields'):
        canonicalize_composition('5 4 2')


def test_parse_glycoform():
    # Test string input
    result = parse_glycoform("H5N4F1A2")
    assert result["H"] == 5
    assert result["N"] == 4
    assert result["F"] == 1
    assert result["A"] == 2
    result = parse_glycoform("H9N2")
    assert result["high_Man"] == 1
    result = parse_glycoform("H5N4F2A2")
    assert result["antennary_Fuc"] == 1
    # Test dict input
    result = parse_glycoform({"Hex": 5, "HexNAc": 4, "dHex": 1, "Neu5Ac": 2})
    print(result)
    assert result["complex"] == 1
    assert result["high_Man"] == 0
    # Long-form composition strings go through canonicalize_composition instead of parsing to all zeros
    assert parse_glycoform("Hex5HexNAc4dHex1NeuAc2") == parse_glycoform("H5N4F1A2")
    assert parse_glycoform("H5N4F1E1L1") == parse_glycoform("H5N4F1A2")  # sialic acids of known linkage count as sialic acids
    # The composition rules approximate process_for_glycoshift's structural definitions: Man5 is high-mannose, H5N4 complex, H6N3 hybrid
    assert [(r['high_Man'], r['complex'], r['hybrid']) for r in map(parse_glycoform, ("H5N2", "H5N4", "H6N3"))] == [(1, 0, 0), (0, 1, 0), (0, 0, 1)]
    # N-glycan type rules are not applied to other classes: an O-glycan N2F1 is no high-mannose glycan
    assert parse_glycoform("N2F1")['high_Man'] == 1
    assert parse_glycoform("N2F1", glycan_class = 'O') == {'H': 0, 'N': 2, 'A': 0, 'F': 1, 'G': 0}


def test_presence_to_matrix():
    df = pd.DataFrame({
        'glycan': ['Gal(b1-4)GlcNAc', 'Man(a1-3)Man', 'Gal(b1-4)GlcNAc'],
        'Species': ['Human', 'Mouse', 'Human']
    })
    result = presence_to_matrix(df)
    assert result.loc['Human', 'Gal(b1-4)GlcNAc'] == 2
    assert result.loc['Mouse', 'Man(a1-3)Man'] == 1


def test_process_for_glycoshift():
    df = pd.DataFrame(
        index=['PROT1_123_H5N4F1A2', 'PROT1_124_H3N3F1A1'],
        data={'abundance': [1.0, 2.0]}
    )
    result, features = process_for_glycoshift(df)
    assert 'Glycosite' in result.columns
    assert 'Glycoform' in result.columns
    assert 'HexNAc' in features
    assert 'Hex' in features
    df = pd.DataFrame(
        index = ['PROT1_123_[H5N4A2F1]', 'PROT1_124_[H3N3A1F1]'],
        data = {'abundance': [1.0, 2.0]}
    )
    result, features = process_for_glycoshift(df)
    # Byonic compositions in the index are compositions, not sequences
    df = pd.DataFrame(index = ['PROT1_123_HexNAc(4)Hex(5)Fuc(1)NeuAc(2)', 'PROT1_124_HexNAc(3)Hex(3)Fuc(1)'],
                      data = {'abundance': [1.0, 2.0]})
    result, features = process_for_glycoshift(df)
    assert result.Glycoform.tolist() == [{'HexNAc': 4, 'Hex': 5, 'dHex': 1, 'Neu5Ac': 2},
                                         {'HexNAc': 3, 'Hex': 3, 'dHex': 1}]
    assert result.complex.tolist() == [1, 1]  # H3N3F1 is a monoantennary complex glycan, as the structural definition calls it
    df = pd.DataFrame(index = ['PROT1_12_Neu5Ac(a2-3)Gal(b1-3)[Neu5Ac(a2-6)]GalNAc', 'PROT1_12_Gal(b1-3)GalNAc'], data = {'abundance': [1.0, 2.0]})
    assert 'high_Man' in process_for_glycoshift(df)[1]
    result, features = process_for_glycoshift(df, glycan_class = 'O')
    assert features == ['Hex', 'HexNAc', 'Neu5Ac']  # an O-glycan has no GlcNAc(b1-2)Man antenna, so it was called high_Man
    with pytest.raises(ValueError, match = 'mixes sequences'):
        process_for_glycoshift(pd.DataFrame({'abundance': [1.0, 2.0]}, index = ['PROT1_12_Gal(b1-3)GalNAc', 'PROT1_12_H1N1']))


def test_linearcode_to_iupac():
    assert linearcode_to_iupac("Ma3(Ma6)Mb4GNb4GN;") == 'Man(a1-3)[Man(a1-6)]Man(b1-4)GlcNAc(b1-4)GlcNAc'
    for linearcode, glycan in [("Wa4Wa;", "Kdo(a2-4)Kdo"), ("Eb1Ga;", "Fruf(b2-1)Glc"), ("A?4GN;", "Gal(?1-4)GlcNAc"), ("Ax4GN;", "Gal(?1-4)GlcNAc"), ("Ab?GN;", "Gal(b1-?)GlcNAc"),
                               ("NNa3Ab4(Fa3)GN[6S]b;", "Neu5Ac(a2-3)Gal(b1-4)[Fuc(a1-3)]GlcNAc6S"), ("Ab3/4GN;", "Gal(b1-3/4)GlcNAc")]:  # ketoses link from C2, unknown anomers and positions
        assert canonicalize_iupac(linearcode) == glycan
    # ' for the other configuration, ^ for the other ring, ~ for both; modifications in one bracket; Neu, Neu5Gc (NJ, or NG in LiCoRR), D-allose, D-apiose; a ceramide after # or :, an open-chain reducing end as o; a peptide after ; is the carrier and is dropped
    for linearcode, glycan in [("F'a3G;", "D-Fuc(a1-3)Glc"), ("A^b3A;", "Galf(b1-3)Gal"), ("R^a5R;", "Ara(a1-5)Araf"), ("A~b3A;", "L-Galf(b1-3)Gal"), ("A[3S,6S]b4GN;", "Gal3S6S(b1-4)GlcNAc"),
                               ("A[3S6S]b4GN;", "Gal3S6S(b1-4)GlcNAc"), ("Na8NNa3A;", "Neu(a2-8)Neu5Ac(a2-3)Gal"), ("NGa6Ab4GN;", "Neu5Gc(a2-6)Gal(b1-4)GlcNAc"), ("NN[9T]a6A;", "Neu5Ac9Ac(a2-6)Gal"),
                               ("Ob4G;", "D-All(b1-4)Glc"), ("Pb3G;", "D-Apif(b1-3)Glc"), ("Ab3ANb4(NNa3)Ab4G#Cer", "Gal(b1-3)GalNAc(b1-4)[Neu5Ac(a2-3)]Gal(b1-4)Glc1Cer"), ("Ab4G:C", "Gal(b1-4)Glc1Cer"),
                               ("A[?S]b4Go", "GalOS(b1-4)Glc-ol"), ("A[S]b4G[P]o", "GalOS(b1-4)GlcOP-ol"), ("G[2NS,6S]a4I[2S]a4G[2Q];", "GlcN2S6S(a1-4)IdoA2S(a1-4)GlcN"), ("M[2N]b4G;", "ManNAc(b1-4)Glc"), ("Ab3ANa;S/T", "Gal(b1-3)GalNAc"),
                               ("Ma2Ma3(Ma6)Mb4GNb4GN;Asn", "Man(a1-2)Man(a1-3)[Man(a1-6)]Man(b1-4)GlcNAc(b1-4)GlcNAc"),
                               ("Ab4GNb2Ma3(Ma6)Mb4GNb4GN,NNa?", "{Neu5Ac(a2-3/6)}Gal(b1-4)GlcNAc(b1-2)Man(a1-3)[Man(a1-6)]Man(b1-4)GlcNAc(b1-4)GlcNAc"),  # GlycomeAtlas' floating parts after commas, and its Hex and HexNAc
                               ("ZN??Z??Ab3ANb4(NNa3)Ab4G#Cer", "HexNAc(?1-?)Hex(?1-?)Gal(b1-3)GalNAc(b1-4)[Neu5Ac(a2-3)]Gal(b1-4)Glc1Cer"), ("A#Cer", "Gal1Cer"), ("M[6EP]a6M;", "Man6Aep(a1-6)Man")]:
        assert canonicalize_iupac(linearcode) == glycan
    for linearcode, message in [("{nGb4}", "repeats"), ("NNa6=1%|1%Ab4GN;", "anchored"), ("A[2X]b4G;", "modifications"), ("NN'a3A;", "no other configuration"), ("Ab4Gob3G;", "not LinearCode"),
                                ("A-b4G;", "not LinearCode"), ("A[3SX6S]b4G;", "modifications"), ("Ab4G,NNo;", "open-chain"), ("A[N]b4G;", "where its amino group sits"), ("Ab4)G;", "not LinearCode"), ("AG;", "no linkage")]:
        with pytest.raises(ValueError, match = message):
            linearcode_to_iupac(linearcode)


def test_glycan_to_linearcode():
    # the more frequent residue continues the main chain (GlcNAc over Man, Gal over Fuc), then the lower position; the other branches follow in that order in parentheses
    for glycan, linearcode in [("Man(a1-3)[Man(a1-6)]Man(b1-4)GlcNAc(b1-4)GlcNAc", "Ma3(Ma6)Mb4GNb4GN;"), ("Neu5Ac(a2-3)Gal(b1-4)[Fuc(a1-3)]GlcNAc6S", "NNa3Ab4(Fa3)GN[6S];"),
                               ("Gal(b1-3)GalNAc(b1-4)[Neu5Ac(a2-3)]Gal(b1-4)Glc1Cer", "Ab3ANb4(NNa3)Ab4G#Cer"),
                               ("Neu5Ac(a2-3)Gal(b1-4)GlcNAc(b1-2)Man(a1-3)[GlcNAc(b1-4)][Neu5Gc(a2-6)Gal(b1-4)GlcNAc(b1-2)Man(a1-6)]Man(b1-4)GlcNAc(b1-4)[Fuc(a1-6)]GlcNAc", "GNb4(NNa3Ab4GNb2Ma3)(NJa6Ab4GNb2Ma6)Mb4GNb4(Fa6)GN;"),
                               ("{Neu5Ac(a2-?)}Gal(b1-4)GlcNAc(b1-2)Man(a1-3)[Man(a1-6)]Man(b1-4)GlcNAc(b1-4)GlcNAc", "Ab4GNb2Ma3(Ma6)Mb4GNb4GN,NNa?;"), ("D-Fuc(a1-3)Glc", "F'a3G;"), ("Ara(a1-3)Araf", "R^a3R;"),
                               ("GlcNS6S(a1-4)IdoA2S(a1-4)GlcNS", "G[2NS,6S]a4I[2S]a4G[2NS];"), ("All(b1-4)D-All", "O'b4O;"), ("Gal(b1-4)GlcNAc-ol", "Ab4GNo;"), ("GalOS(b1-4)Glc6P-ol", "A[S]b4G[6P]o;"), ("GlcNAc1Asn", "GN;N"), ("Gal(b1-3)GalNAc1Ser", "Ab3AN;S"),
                               ("HexNAc(?1-?)Hex(?1-?)Gal(b1-3)GalNAc(b1-4)[Neu5Ac(a2-3)]Gal(b1-4)Glc1Cer", "ZN??Z??Ab3ANb4(NNa3)Ab4G#Cer")]:
        assert glycan_to_linearcode(glycan) == linearcode
    for glycan in ["Neu4Ac5Ac(a2-3)Gal", "Neu5Ac9Ac(a2-6)Gal(b1-3)GalNAc", "GalOS(b1-4)Glc-ol", "Kdo(a2-4)Kdo", "Fruf(b2-1)Glc", "Glc(a1-2)Fruf", "Man6P(a1-2)Man", "GlcN(a1-4)GlcA", "ManNAc(b1-4)Glc",
                   "Galf(b1-3)Gal", "Gal(?1-?)GlcNAc", "Gal(b1-3/4)GlcNAc", "Glc(b1-?)[Glc(b1-?)]Glc", "Man6PEtN(a1-2)Man", "Glc6PCho(b1-3)Gal", "Neu5Ac8Me(a2-3)Gal", "Neu(a2-8)Neu5Ac(a2-3)Gal", "Glc1Cer", "Man6Aep(a1-6)Man", "Hexf(?1-?)Xyl"]:
        assert canonicalize_iupac(glycan_to_linearcode(glycan)) == canonicalize_iupac(glycan)
    for glycan, message in [("GlcNAc1P(a1-6)Man", "substituent"), ("Qui(b1-3)Gal", "not a residue"), ("LDManHep(a1-3)Kdo", "not a residue"), ("Glc6Vac(b1-2)Glc", "substituent"),
                            ("{Fuc^(a1-3)|Fuc^(a1-6)}GlcNAc(b1-4)GlcNAc", "anchored floating parts"), ("Glc(a1-2)Fru(b1-2)Fru", "not from its anomeric carbon"),
                            ("Gal(b1-4)Foo", "'Foo'.*not a residue"), ("3,6-Anhydro-Gal(a1-3)Gal", "not a residue"), ("GlcNGc(b1-4)Glc", "amino group"), ("D-Hex(a1-3)Gal", "not a residue"), ("Gal(b1-P-4)Glc", "not a linkage"),
                            ("{Neu5Ac}Gal(b1-4)Glc", "floating part"), ("{Neu5Ac(a1-3)}Gal(b1-4)Glc", "links from C1, not from its anomeric carbon")]:
        with pytest.raises(ValueError, match = message):
            glycan_to_linearcode(glycan)


def test_csdb_linear():
    # csdb_to_iupac reads CSDB Linear as a tree: substituents are residues of their own (Ac(1-2) on an amino sugar is its N-acetyl), phosphates and sulfates sit in the linkage, side chains share one bracket
    for csdb, glycan in [("Ac(1-5)aXNeup(2-3)bDGalp(1-4)[aLFucp(1-3),Ac(1-2)]?DGlcpN", "Neu5Ac(a2-3)Gal(b1-4)[Fuc(a1-3)]GlcNAc"),
                         ("Ac(1-2)[Ac(1-3)]bLRhapN3N(1-3)[Ac(1-2)]bDGlcpN", "RhaNAc3NAc(b1-3)GlcNAc"), ("Ac(1-2)[Ac(1-3)]bDManpN3NA(1-4)?DGlcp", "ManNAcA3NAc(b1-4)Glc"),  # diamino sugars, in lib's spelling
                         ("Ac(1-2)[Ac(1-4)]bDQuipN4N(1-3)?DGalp", "QuiNAc4NAc(b1-3)Gal"), ("NH2(1-6)aDGalpA(1-3)?DGlcp", "GalA6N(a1-3)Glc"),  # an amide of the carboxyl group
                         ("xXEtN(1-P-7)aXKdop(2-4)?XKdop", "Kdo7PEtN(a2-4)Kdo"), ("Ac(1-2)aDGlcpN(1-P-6)?DManp", "GlcNAc1P(a1-6)Man"),  # phosphates in the linkage
                         ("Ac(1-2)[xRLac(2-3)]bDGlcpN(1-4)?DGlcp", "GlcNAc3Lac(b1-4)Glc"), ("x?Pyr(2-6:2-4)bDGalp(1-3)?DGlcp", "Gal4Pyr6Pyr(b1-3)Glc"),
                         ("Ac(1-2)aDGlcpN(1-3)[lR3HOBut(1-4)]bDQuip4N(1-2)?DManp", "GlcNAc(a1-3)Qui4NHb(b1-2)Man"),
                         ("bDGalp(1-4)?DGlcp(1-1)CER", "Gal(b1-4)Glc1Cer"), ("aLRhap(1-3)aLRhap(1-2)x?Gro", "Rha(a1-3)Rha1Gro"), ("Ac(1-2)aDGalpN(1-P-P-1)Und", "GalNAc1PP"),  # aglycones and carriers
                         ("aDGalp(1-3)aDGlcp(1-3)aLRhap(1-4)xDRib-ol(5-P", "Gal(a1-3)Glc(a1-3)Rha(a1-4)Rib5P-ol"), ("<<bDGalp(1-3)|bDGalp(1-4)>>[Ac(1-2)]?DGlcpN", "Gal(b1-3/4)GlcNAc"),
                         ("[25%Ac(1-4),35%Ac(1-3)]aLRhap(1-2)?DGlcp // O-acetylation varies", "Rha3Ac4Ac(a1-2)Glc"),
                         ("?DGlcp(1-3)?XLDmanHepp(1-3)[?DGlcp(1-4)<<?DGlcpN(1-6)|?DGlcpN(1-7)>>]?XLDmanHepp(1-5)?XKdo?", "Glc(?1-3)LDManHep(?1-3)[Glc(?1-4)GlcN(?1-6/7)]LDManHep(?1-5)Kdo"),
                         ("-1)bDFruf(2-3)bDFruf(2-", "Fruf(b2-3)Fruf(b2-1)Fruf")]:  # a repeating unit
        assert canonicalize_iupac(csdb) == glycan
    # glycan_to_csdb writes CSDB's own order: a sugar chain before a substituent, then the lower acceptor position; side chains in one bracket, the higher position first
    for glycan, csdb in [("Neu5Ac(a2-3)Gal(b1-4)[Fuc(a1-3)]GlcNAc", "aLFucp(1-3)[Ac(1-5)aXNeup(2-3)bDGalp(1-4),Ac(1-2)]?DGlcpN"),
                         ("Man(a1-3)[Man(a1-6)]Man(b1-4)GlcNAc(b1-4)[Fuc(a1-6)]GlcNAc", "aDManp(1-3)[aDManp(1-6)]bDManp(1-4)[Ac(1-2)]bDGlcpN(1-4)[aLFucp(1-6),Ac(1-2)]?DGlcpN"),
                         ("Kdo(a2-4)[LDManHep(a1-5)]Kdo7PEtN", "aXKdop(2-4)[xXEtN(1-P-7),aXLDmanHepp(1-5)]?XKdop"), ("Neu5Ac(a2-8)Neu5Ac9Ac(a2-3)Gal", "Ac(1-5)aXNeup(2-8)[Ac(1-9),Ac(1-5)]aXNeup(2-3)?DGalp"),
                         ("GlcNAc(b1-6)Man6P", "Ac(1-2)bDGlcpN(1-P-6)?DManp"), ("Gal(b1-3/4)GlcNAc", "<<bDGalp(1-3)|bDGalp(1-4)>>[Ac(1-2)]?DGlcpN"), ("Gal(b1-4)Glc1Cer", "bDGalp(1-4)?DGlcp(1-1)CER"),
                         ("QuiNAc4NAc(b1-3)Gal", "Ac(1-2)[Ac(1-4)]bDQuipN4N(1-3)?DGalp"), ("Rha(a1-4)Rib5P-ol", "aLRhap(1-4)xDRib-ol(5-P"), ("L-4dThrHexA4en(a1-4)GlcNAc6S", "aL4dthrHexp4enA(1-4)[S-6),Ac(1-2)]?DGlcpN"),
                         ("Gal4Pyr6Pyr(b1-3)Glc", "x?Pyr(2-6:2-4)bDGalp(1-3)?DGlcp")]:
        assert glycan_to_csdb(glycan) == csdb
        assert canonicalize_iupac(csdb) == canonicalize_iupac(glycan) if glycan != "GlcNAc(b1-6)Man6P" else canonicalize_iupac(csdb) == "GlcNAc1P(b1-6)Man"  # a phosphodiester reads back on its donor
    for glycan in ["IdoA2S(a1-4)GlcN2S6S", "MurNAc(b1-4)GlcNAc", "GalNAcAOAcN(a1-4)GalNFoA(a1-3)QuiNAc", "GalOMeNAla(a1-3)LDManHep", "D-Rha4NFo(a1-2)Gal", "Pse5Ac7Ac(a2-4)Gal",
                   "3,6-Anhydro-L-Gal(a1-3)Gal", "2,5-Anhydro-Man-ol", "Neu1N5Ac", "GalOS(b1-4)GlcNAc", "HexNAc(?1-4)Hex", "Manf1Me", "GlcN1P", "Gal6F(b1-4)Glc", "Man3PMe(a1-2)Man", "8eLeg5Ac7Ac(a2-4)Gal"]:
        assert canonicalize_iupac(glycan_to_csdb(glycan)) == canonicalize_iupac(glycan)
    assert canonicalize_iupac(glycan_to_csdb("Bac2Ac4Ac(b1-3)GalNAc")) == "QuiNAc4NAc(b1-3)GalNAc"  # bacillosamine is CSDB's DQuipN4N, which lib also spells QuiNAc4NAc
    assert canonicalize_iupac(glycan_to_csdb("GalAAla(a1-4)Glc")) == "GalA6Ala(a1-4)Glc"  # the alanine amide, x?Ala(1-6) in CSDB, which lib also spells positionally
    for glycan, message in [("{Fuc(a1-?)}Gal(b1-4)GlcNAc", "floating parts"), ("Man(a1-P-6)Man", "not a linkage CSDB Linear can write"), ("GlcNAcN(b1-4)GlcNAc", "where its amino groups sit"),
                            ("Ins", "not a residue CSDB Linear can write")]:
        with pytest.raises(ValueError, match = message):
            glycan_to_csdb(glycan)
    with pytest.raises(ValueError, match = "glycowork cannot hold"):
        csdb_to_iupac("Ac(1-2)[Fo(1-3)]bLRhapN3N(1-3)bDManp(1-3)aDGalp(1-2)xL4dEry-ol")
    # a reducing end right after an alternative, a sulfated or N-acylated alditol, a bare amine in lib's spelling, and a lipid carrier on a non-sugar
    for glycan in ["Man(a1-3/6)Man", "Neu5Ac(a2-3/6)Gal1Cer", "Gal(b1-3)GalN2Suc-ol", "Man(a1-3)[Man(a1-6)]Man(a1-4)GlcOEtNN", "GlcN2Me2Ole3Cm(b1-4)Glc"]:
        assert canonicalize_iupac(glycan_to_csdb(glycan)) == canonicalize_iupac(glycan)
    with pytest.raises(ValueError):
        csdb_to_iupac("xXEtN(1-P-P-1)Und")
    # glyceric acid, which CSDB files with its lipids (lDGroA): an ester or amide through its carboxyl, its phosphate on O-2, and at the reducing end the glycoside of O-2 or the 3-phosphate; serinol is an amide through its amino group
    for glycan, csdb in [("Glc2GroA", "l?GroA(1-2)?DGlcp"), ("Gal(b1-4)Glc6PGroA", "bDGalp(1-4)[l?GroA(2-P-6)]?DGlcp"), ("Glc(a1-6)Glc1GroA", "aDGlcp(1-6)?DGlcp(1-2)l?GroA"), ("GlcA1PGroA6N", "NH2(1-6)?DGlcpA(1-P-3)l?GroA"),
                         ("QuiNAc4NGroA", "Ac(1-2)[l?GroA(1-4)]?DQuipN4N"), ("GalAGroN(b1-3)GalNAc", "x?GroN(2-6)bDGalpA(1-3)[Ac(1-2)]?DGalpN")]:
        assert glycan_to_csdb(glycan) == csdb and csdb_to_iupac(csdb) == glycan
    assert csdb_to_iupac("bLAraf(1-2)l?GroA") == "Araf1GroA" and csdb_to_iupac("lDGroA(2-P-6)aDGlcp(1-4)?DGalp") == "Glc6PGroA(a1-4)Gal"  # as CSDB's own records write them
    for csdb, glycan in [("-4)[lDGroA(2-P-6)]aDGlcp(1-4)bDGalp(1-4)bDGlcp(1-3)[Ac(1-2)]bDGlcpN(1-", "Glc6PGroA(a1-4)Gal(b1-4)Glc(b1-3)GlcNAc(b1-4)Glc6PGroA"),  # CSDB repeating units
                         ("-3)[x?GroN(2-6)]bDGlcpA(1-4)bDGlcp(1-4)bDGalpA(1-3)[Ac(1-2)]bDGlcpN(1-", "GlcA6GroN(b1-4)Glc(b1-4)GalA(b1-3)GlcNAc(b1-3)GlcA6GroN"), ("-3)[x?Thr(2-6)]bDGlcpA(1-3)aLRhap(1-", "GlcA6Thr(b1-3)Rha(a1-3)GlcA6Thr")]:
        assert canonicalize_iupac(csdb) == glycan
    for csdb in ["lDGroA(3-P-6)aDGlcp", "lDGroA(2-3)bDGlcp", "aDGlcp(1-3)lDGroA", "aDGlcp(1-P-2)lDGroA"]:  # linkages of glyceric acid that glycowork has no name for
        with pytest.raises(ValueError):
            csdb_to_iupac(csdb)
    for glycan in ["GalNAc3PGroAN", "Glc3PGroAN"]:  # a glyceramide phosphate, whose amide made an amino sugar of the residue
        with pytest.raises(ValueError):
            glycan_to_csdb(glycan)
    # a repeating unit is read like an oligomer and ends in a copy of its first main-chain residue, whose side chains stay in brackets; the phosphate between units is written at either end
    for csdb, glycan in [("-2)[lS3HOBut(1-4)]aDQuip4N(1-4)[Ac(1-2)]bDGalpN(1-4)aLRhap(1-3)[30%Ac(1-6),Ac(1-2)]bDGlcpN(1-", "Qui4NHb(a1-4)GalNAc(b1-4)Rha(a1-3)GlcNAc6Ac(b1-2)Qui4NHb"),  # acyls CSDB files as lipids
                         ("-2)[lRLac(2-4)bDGlcp(1-3)]aDGlcpA(1-3)aDManp(1-", "[Glc4Lac(b1-3)]GlcA(a1-3)Man(a1-2)GlcA"), ("-4)[aXColp(1-6),aXColp(1-3)]aDGlcp(1-4)aDGalp(1-3)[Ac(1-2)]aDGlcpN(1-", "[Col(a1-6)][Col(a1-3)]Glc(a1-4)Gal(a1-3)GlcNAc(a1-4)Glc"),
                         ("-3)[Ac(1-2)]aDGlcpN(1-P-", "GlcNAc1P(a1-3)GlcNAc1P"), ("-P-3)aDGlcp(1-4)bDGalp(1-", "Glc(a1-4)Gal1P(b1-3)Glc"), ("-4)aDGalp(1-2)x?Gro(3-P-", "Gal(a1-2)Gro3P(3-4)Gal"),
                         ("-4)bDGalp(1-4)[Ac(1-2)]bDGlcp(1-3)bDGalf(1-4)[Ac(1-2)]bDGlcpN(1-2)xDRib-ol(1-P-", "Gal(b1-4)Glc2Ac(b1-3)Galf(b1-4)GlcNAc(b1-2)Rib1P-ol(1-4)Gal"),
                         ("-3)[lS3HOBut(1-2)xDAla?(1-4)]bDQuip4N(1-6)aDGlcp(1-3)[Ac(1-2)]aLQuipN(1-3)[Ac(1-2)]aDGlcpN(1-", "Qui4NAlaHb(b1-6)Glc(a1-3)L-QuiNAc(a1-3)GlcNAc(a1-3)Qui4NAlaHb"),
                         ("-2)[lSLac(2-3)aDGlcp(1-3)]aLRhap(1-2)aLRhap(1-4)[<<35%Ac(1-3)|35%Ac(1-2)>>]bDGalp(1-3)[Ac(1-2)]bDGalpN(1-", "[Glc3Lac(a1-3)]Rha(a1-2)Rha(a1-4)Gal2/3Ac(b1-3)GalNAc(b1-2)Rha"),
                         ("-3)[bDXulf(2-2)]aLRhap(1-3)[bDXulf(2-2)]bLRhap(1-", "[Xulf(b2-2)]Rha(a1-3)[Xulf(b2-2)]Rha(b1-3)Rha"), ("-3)[Ac(1-2)]aLRhap(1-3)[xXMal(1-4)]bDQuip4N(1-", "Rha2Ac(a1-3)Qui4NMal(b1-3)Rha2Ac"),
                         ("-4)[Ac(1-5)[Ac(1-7)]aX8eAcip(2-6)]aDGalp(1-3)[Ac(1-2)]aLFucpN(1-3)[Ac(1-2)]aDFucpN(1-", "[8eAci5Ac7Ac(a2-6)]Gal(a1-3)FucNAc(a1-3)D-FucNAc(a1-4)Gal"),
                         ("-2)[x?Gro?N(2-6)]bDGalpA(1-3)[Ac(1-2)]bDGlcpN(1-", "GalAGroN(b1-3)GlcNAc(b1-2)GalAGroN"), ("-4)[lDGro?A(2-P-6)]aDGlcp(1-4)bDGalp(1-", "Glc6PGroA(a1-4)Gal(b1-4)Glc6PGroA"),
                         ("Ac(1-2)bDGlcpN(1-2)[xLAla?(1-6)]bDGlcpA(1-3)[Ac(1-2)]aDGlcpN(1-2)xDGal-ol", "GlcNAc(b1-2)GlcA6Ala(b1-3)GlcNAc(a1-2)Gal-ol")]:
        assert canonicalize_iupac(csdb) == glycan
    for glycan, csdb in [("Xulf(b2-3)D-Fuc", "bDXulf(2-3)?DFucp"), ("8eAci5Ac7Ac(a2-6)Gal", "Ac(1-5)[Ac(1-7)]aX8eAcip(2-6)?DGalp"), ("Rha2Ac(a1-3)Qui4NMal", "Ac(1-2)aLRhap(1-3)[xXMal(1-4)]?DQuip4N")]:
        assert glycan_to_csdb(glycan) == csdb and canonicalize_iupac(csdb) == glycan
    for csdb in ["-3)[<<x?Thr(2-6)|x?Ser(2-6)>>]bDGlcpA(1-3)aLRhap(1-", "Ac(1-2)aDGlcpN(1-4)[Ac(1-7),<<lS3HOBut(1-5)|Ac(1-5)>>]?XLeg"]:  # alternatives of different groups are two glycans
        with pytest.raises(ValueError, match = "alternatives"):
            canonicalize_iupac(csdb)
    for csdb in ["-6)xXEtN(1-P-6)aDGlcp(1-3)bDGalp(1-", "aDGlcp(1-3)xLSer(2-6)bDGalpA(1-3)?DGlcp"]:  # a unit that starts with a substituent, and a sugar on one
        with pytest.raises(ValueError, match = "sugar on a substituent"):
            csdb_to_iupac(csdb)


def test_iupac_extended_to_condensed():
    assert iupac_extended_to_condensed("β-D-Galp-(1→4)-β-D-GlcpNAc-(1→") == 'D-Gal(β1→4)D-GlcNAc'
    assert iupac_extended_to_condensed("α-D-Neup5Ac-(2→3)-β-D-Galp-(1→4)-β-D-GlcpNAc-(1→") == 'D-Neu5Ac(α2→3)D-Gal(β1→4)D-GlcNAc'
    for ext, condensed in [("?-Kdop-(2→", "Kdo"), ("α-Kdop-(2→4)-?-Kdop-(2→", "Kdo(a2-4)Kdo"), ("α-Neup5Ac-(2→3)-?-Galp-(1→", "Neu5Ac(a2-3)Gal")]:  # an unknown anomer without D-/L-
        assert canonicalize_iupac(ext) == condensed
    # ...and back from IUPAC-condensed, which round-trips through canonicalize_iupac
    assert glycan_to_iupac_extended("Neu5Ac(a2-3)Gal(b1-4)GlcNAc") == "α-D-Neup5Ac-(2→3)-β-D-Galp-(1→4)-?-D-GlcpNAc-(1→"
    assert glycan_to_iupac_extended("Man(a1-3)[Man(a1-6)]Man(b1-4)GlcNAc(b1-4)[Fuc(a1-6)]GlcNAc") == "α-D-Manp-(1→3)-[α-D-Manp-(1→6)]-β-D-Manp-(1→4)-β-D-GlcpNAc-(1→4)-[α-L-Fucp-(1→6)]-?-D-GlcpNAc-(1→"
    assert glycan_to_iupac_extended("Gal(b1-3)GalNAc-ol") == "β-D-Galp-(1→3)-D-GalNAc-ol"
    assert glycan_to_iupac_extended("Gal(b1-4)Glc1Cer") == "β-D-Galp-(1→4)-?-D-Glcp1Cer"
    assert glycan_to_iupac_extended("Galf(b1-?)L-Gal") == "β-D-Galf-(1→?)-?-L-Galp-(1→"
    for glycan in ["Neu5Ac(a2-3)Gal(b1-4)GlcNAc", "Man(a1-3)[Man(a1-6)]Man(b1-4)GlcNAc(b1-4)[Fuc(a1-6)]GlcNAc", "Neu5Ac(a2-8)Neu5Ac(a2-3/6)Gal(b1-?)GlcNAc6S",
                   "IdoA2S(a1-4)GlcNS6S", "Glc(a1-2)Fru", "Gal(?1-4)Glc", "Gal(b1-3)GalNAc-ol", "Gal(b1-4)Glc1Cer", "Fuc(a1-2)Galf(b1-3)Araf",
                   "Gal(a1-2)[Abe(a1-3)]Man", "Dig(b1-4)Dig(b1-4)Dig", "Col(a1-2)Gal(b1-3)GlcNAc", "Araf(b1-5)Dha", "Pse(b2-6)Glc(b1-6)Gal", "Ara4N(a1-8)Ko(a2-4)Kdo",  # default configurations of rarer trivial names
                   "GlcNAc(b1-4)MurNAc(b1-4)GlcNAc", "Glc(b1-4)Dig3Me", "Gal6Aep(a1-2)Gal(b1-4)Glc1Cer", "Neu5Pp(a2-8)Neu5Pp", "Glc(a1-5)Ko2Me", "GlcNAc(b1-4)GlcNProp", "Rha(a1-2)Rha1Prop",  # the ring p before substituents, never the p ending one
                   "Rib5P-ol(5-1)Rib5P-ol(5-1)Rib5P-ol", "Rib5P-ol(5-6)GalNAc(b1-4)GalNAc(a1-3)GlcNAc6PEtN(a1-2)Rib5P-ol", "Glc-ol(1-6)Gal"]:  # starting with an alditol
        assert canonicalize_iupac(glycan_to_iupac_extended(glycan)) == glycan
    for glycan in ["{Fuc(a1-?)}Gal(b1-4)GlcNAc", "Hex(b1-4)GlcNAc", "6dTal(a1-3)Glc"]:  # floating parts, wildcards, and residues without a trivial name have no IUPAC-extended spelling
        with pytest.raises(ValueError):
            glycan_to_iupac_extended(glycan)


def test_get_class():
    assert get_class("GalNAc(b1-3)GalNAc") == "O"
    assert get_class("GlcNAc(b1-4)GlcNAc") == "N"
    assert get_class("Glc-ol") == "free"
    assert get_class("Glc1Cer") == "lipid"
    assert get_class("Gal(b1-4)Glc") == "lipid/free"
    assert get_class("Fuc(a1-3)[Gal(b1-4)]Glc") == "lipid/free"  # 3-FL as canonicalize_iupac writes it
    assert get_class("UnknownGlycan") == ""
    assert get_class("IdoA2S(a1-4)2,5-Anhydro-Man") == "" and get_class("Gal(b1-4)3,6-Anhydro-L-Gal") == "" and get_class("Rha(a1-3)2,5-Anhydro-Man-ol") == "free"  # an anhydro sugar at the reducing end
    assert get_class("[Glc(b1-3)]Glc(b1-6)Glc") == "repeat"
    assert get_class("Gal(b1-3)GalNAc1Ser") == "O"  # amino-acid aglycones, as canonicalize_iupac keeps them
    assert get_class("Man(a1-3)[Man(a1-6)]Man(b1-4)GlcNAc(b1-4)GlcNAc1Asn") == "N"
    assert get_class("Man(a1-2)Man(a1-3)[Man(a1-3)[Man(a1-6)]Man(a1-6)]Man(b1-4)GlcNAc") == "N"  # Endo H product / cytosolic free N-glycan, one GlcNAc left
    assert get_class("Man(a1-3)[Man(a1-6)]Man(b1-4)GlcNAc(b1-4)[Fuc(a1-3/6)]GlcNAc") == "N"  # core fucose of unknown position
    assert get_class("Man(a1-3)[Man(a1-6)]Man(b1-4)GlcNAc(b1-4)[Gal(b1-4)Fuc(a1-6)]GlcNAc") == "N"  # galactosylated core fucose (invertebrates)
    assert get_class("GlcNAc(b1-4)GlcNAc(b1-4)GlcNAc(b1-4)[Fuc2Me(a1-6)]GlcNAc") == "O"  # Nod factor backbone, no N-glycan core
    assert get_class("GlcNAc(b1-2)Man(a1-6)Man(b1-4)[Gal(a1-4)Fuc(a1-3)]GlcNAc(b1-4)[Gal(b1-4)Fuc(a1-6)]GlcNAc") == "N"  # core fucose on the distal GlcNAc as well (nematodes)
    assert get_class("Man(a1-3)[Man(a1-6)]Man(b1-4)[Gal(a1-4)Fuc(a1-3)]GlcNAc") == "N"  # the same core after an endoglycosidase, one GlcNAc left


def test_enforce_class():
    # Test N-glycan
    assert enforce_class("GlcNAc(b1-4)GlcNAc", "N") == True
    assert enforce_class("Man(a1-2)Man(a1-3)[Man(a1-3)[Man(a1-6)]Man(a1-6)]Man(b1-4)GlcNAc", "N") == True
    assert enforce_class("Man(a1-2)Man(a1-3)[Man(a1-3)[Man(a1-6)]Man(a1-6)]Man(b1-4)GlcNAc", "O") == False
    assert enforce_class("Man(a1-2)Man(a1-3)[Man(a1-3)[Man(a1-6)]Man(a1-6)]Man(b1-4)GlcNAc-ol", "free") == False
    assert enforce_class("Man(a1-3)[Man(a1-6)]Man(b1-4)GlcNAc(b1-4)[Fuc(a1-3/6)]GlcNAc", "O") == False
    assert enforce_class("Man(a1-3)[Man(a1-6)]Man(b1-4)GlcNAc(b1-4)[Fuc(a1-3/6)]GlcNAc", "N") == True
    assert enforce_class("GalNAc(b1-3)GalNAc", "N") == False
    # Test O-glycan
    assert enforce_class("GalNAc(b1-3)GalNAc", "O") == True
    # Test with confidence override
    assert enforce_class("GalNAc(b1-3)GalNAc", "N", conf=0.9, extra_thresh=0.3) == True
    # Test with mismatch
    assert enforce_class("GalNAc(b1-3)GalNAc", "N") == False
    assert enforce_class("GalNAc(b1-3)GalNAc", "glycoRNA") == False


def test_in_lib():
    library = {'Gal': 0, 'GlcNAc': 1, 'b1-4': 2, 'a2-3': 3, 'Neu5Ac': 4}
    assert in_lib("Gal(b1-4)GlcNAc", library) == True
    assert in_lib("Gal(b1-4)Unknown", library) == False
    assert in_lib("Neu5Ac(a2-3)Gal(b1-4)GlcNAc", library) == True


def test_equal_repeats():
    # Test identical repeats
    assert equal_repeats("Gal(b1-4)GlcNAc(b1-3)", "Gal(b1-4)GlcNAc(b1-3)") == True
    # Test shifted repeats
    assert equal_repeats("GlcNAc(b1-3)Gal(b1-3)", "Gal(b1-3)GlcNAc(b1-3)") == True
    # Test different repeats
    assert equal_repeats("Gal(b1-4)GlcNAc(b1-3)", "Man(a1-3)Man(a1-2)") == False


def test_get_matching_indices2():
    # Test simple brackets
    assert list(get_matching_indices("[abc]", '[', ']')) == [(1, 4, 0)]
    # Test nested brackets
    assert list(get_matching_indices("a[b[c]d]e", '[', ']')) == [(4, 5, 1), (2, 7, 0)]
    # Test multiple brackets
    result = list(get_matching_indices("[a][b][c]", '[', ']'))
    assert len(result) == 3
    assert result[0] == (1, 2, 0)
    # Test unmatched brackets
    with pytest.warns(UserWarning, match = "Unmatched opening"):
        assert len(list(get_matching_indices("[a[b", '[', ']'))) == 0
    # Test escaped delimiters
    assert len(list(get_matching_indices(r"[a\[b]", '[', ']'))) == 1
    assert list(get_matching_indices(r"[a\[b]", '[', ']'))[0] == (1, 5, 0)
    # Test extraneous closing delimiter
    with pytest.warns(UserWarning) as rec:  # both an extraneous ']' and an unmatched '['
        assert len(list(get_matching_indices("]abc[", '[', ']'))) == 0
    assert any("extraneous closing" in str(w.message) for w in rec)
    assert any("Unmatched opening" in str(w.message) for w in rec)
    # Test escaped closing delimiter
    assert len(list(get_matching_indices(r"[a\]b]", '[', ']'))) == 1
    assert list(get_matching_indices(r"[a\]b]", '[', ']'))[0] == (1, 5, 0)


def test_is_composition():
    assert is_composition("NeuGc1Hex4HexNAc4deHex1")
    # Byonic, MSFragger-Glyco, pGlyco, and GlycReSoft compositions
    assert is_composition("HexNAc(4)Hex(5)Fuc(1)NeuAc(2)")
    assert is_composition("HexNAc(4)Hex(5)NeuAc(2) % 2204.7724")
    assert is_composition("H(5)N(4)A(2)F(1)")
    assert is_composition("{Fuc:1; Hex:5; HexNAc:4; Neu5Ac:2}")
    # Oxford names and GlycoMod topologies still go to canonicalize_iupac
    assert not is_composition("F(6)A2G(4)2")
    assert not is_composition("(Hex)3 (HexNAc)1 (NeuAc)1 + (Man)3(GlcNAc)2")
    assert not is_composition("Neu5Gc(a2-3)Gal(b1-4)GlcNAc(b1-2)Man(a1-3)[GlcNAc(b1-2)Man(a1-6)]Man(b1-4)GlcNAc(b1-4)[Fuc(a1-6)]GlcNAc")

def test_bracket_removal():
    # Test simple branch removal
    assert bracket_removal("Gal(b1-4)[Fuc(a1-3)]GlcNAc") == "Gal(b1-4)GlcNAc"
    # Test nested branch removal
    assert bracket_removal("Neu5Ac(a2-3)[Neu5Ac(a2-6)[Gal(b1-3)]Gal(b1-4)]GlcNAc") == "Neu5Ac(a2-3)GlcNAc"
    # Test multiple branches
    assert bracket_removal("Gal(b1-4)[Fuc(a1-3)][Man(a1-6)]GlcNAc") == "Gal(b1-4)GlcNAc"


def test_check_nomenclature():
    # Test non-string input
    with pytest.raises(TypeError) as exc_info:
        check_nomenclature(123)
    assert "must be formatted as strings" in str(exc_info.value)
    # Test valid IUPAC format
    assert check_nomenclature("Gal(b1-4)GlcNAc") is None


def test_sanitize_iupac_out_of_range_positions():
    # A position past the last carbon of its residue is almost always a typo; it becomes ?, so that WURCS gets no 'a9-b1' (or 'a0' for an alditol)
    assert sanitize_iupac('Gal(b1-9)Glc') == 'Gal(b1-?)Glc'
    assert sanitize_iupac('Gal(b1-6)Xyl') == 'Gal(b1-?)Xyl'
    assert sanitize_iupac('Fuc(a1-3)[Gal(b1-6)]Ara') == 'Fuc(a1-3)[Gal(b1-?)]Ara'  # the acceptor sits behind a branch
    assert sanitize_iupac('Man(a1-3/6)Xyl') == 'Man(a1-3)Xyl'  # only the impossible alternative goes
    assert canonicalize_iupac('Gal(b1-9)Man') == 'Gal(b1-?)Man'
    assert glycan_to_wurcs('Gal(b1-6)Ara-ol') == glycan_to_wurcs('Gal(b1-?)Ara-ol')
    assert glycan_to_glycoct('Gal(b1-9)Glc') == glycan_to_glycoct('Gal(b1-?)Glc')
    # Only printed when asked for
    with patch('builtins.print') as printed:
        sanitize_iupac('Gal(b1-9)Glc')
        printed.assert_not_called()
        sanitize_iupac('Gal(b1-9)Glc', verbose = True)
        assert 'please re-check the input' in printed.call_args[0][0]
    # Positions that exist stay: C9 of a sialic acid, C11 at the glycolyl group of Neu5Gc, C7 of a heptose, C5 of an alditol, residues without a defined skeleton, and unknown positions
    for glycan in ['Neu5Ac(a2-9)Neu5Ac', 'Neu5Gc(a2-11)Neu5Gc(a2-6)Glc', 'Glc(a1-7)LDManHep', 'Gal(b1-5)Ara-ol', 'Hex(?1-6)HexNAc', 'Gal(b1-?)GlcNAc']:
        assert sanitize_iupac(glycan) == glycan


def test_IUPAC_to_SMILES():
    # Test basic conversion
    glycans = ["Gal(b1-4)GlcNAc"]
    smiles = IUPAC_to_SMILES(glycans)
    assert isinstance(smiles, list)
    assert len(smiles) == 1
    assert all('@' in s for s in smiles)  # SMILES should contain stereochemistry
    # Test multiple glycans
    glycans = ["Gal(b1-4)GlcNAc", "Man(a1-3)Man"]
    smiles = IUPAC_to_SMILES(glycans)
    assert len(smiles) == 2
    smiles = iupac_to_smiles(glycans)
    # Test string input type
    smiles = IUPAC_to_SMILES("Gal(b1-4)GlcNAc")
    # Test a non-IUPAC format, which only converts after canonicalization
    smiles = iupac_to_smiles("F(3)XA2")
    assert '@' in smiles[0]
    # Anything without a defined structure comes back empty rather than raising
    assert IUPAC_to_SMILES(["HexNAc(b1-4)Sia"]) == ['']
    # A composition has no defined structure either, and must not abort the rest of the list
    assert IUPAC_to_SMILES(["HexNAc(4)Hex(5)", "Gal(b1-4)GlcNAc"])[0] == ''
    # An empty cell comes back empty as well, instead of networkx's 'Connectivity is undefined for the null graph', and a list passed as one glycan gets a TypeError naming the problem
    assert IUPAC_to_SMILES(["", "Gal(b1-4)GlcNAc"])[0] == ''
    assert IUPAC_to_SMILES(pd.Series(["Gal(b1-4)GlcNAc", "Fuc(a1-2)Gal"])) == IUPAC_to_SMILES(("Gal(b1-4)GlcNAc", "Fuc(a1-2)Gal")) == IUPAC_to_SMILES(["Gal(b1-4)GlcNAc", "Fuc(a1-2)Gal"])  # a Series or tuple is several glycans, not one
    with pytest.raises(TypeError, match = 'one glycan as an IUPAC-condensed string'):
        glycan_to_smiles(["Gal(b1-4)GlcNAc"])


def test_max_specify_glycan():
    assert max_specify_glycan("Neu5Ac(a2-?)Gal(b1-?)GlcNAc(b1-2)Man(a1-3)[Gal(b1-?)GlcNAc(b1-2)Man(a1-6)]Man(b1-4)GlcNAc(b1-4)[Fuc(a1-6)]GlcNAc") == "Neu5Ac(a2-3/6)Gal(b1-3/4)GlcNAc(b1-2)Man(a1-3)[Gal(b1-3/4)GlcNAc(b1-2)Man(a1-6)]Man(b1-4)GlcNAc(b1-4)[Fuc(a1-6)]GlcNAc"
    assert max_specify_glycan("Fuc(a1-?)Gal(b1-4)Glc") == "Fuc(a1-2)Gal(b1-4)Glc"
    assert max_specify_glycan("GalOS(b1-4)Glc") == "Gal3/6S(b1-4)Glc"
    assert max_specify_glycan("Fuc(a1-?)[Gal(b1-?)]GlcNAc(b1-2)Man(a1-3/6)[Man(a1-?)Man(a1-3/6)Man(b1-4)GlcNAc(b1-4)GlcNAc") == "Fuc(a1-3/4)[Gal(b1-3/4)]GlcNAc(b1-2)Man(a1-3/6)[Man(a1-2/3/6)Man(a1-3/6)Man(b1-4)GlcNAc(b1-4)GlcNAc"
    assert max_specify_glycan("Man(b1-4)GlcNAc(b1-?)GlcNAc") == "Man(b1-4)GlcNAc(b1-4)GlcNAc"
    assert max_specify_glycan("Man(b1-4)GlcNAc(b1-4)[Fuc(a1-?)]GlcNAc") == "Man(b1-4)GlcNAc(b1-4)[Fuc(a1-6)]GlcNAc"
    assert max_specify_glycan("dHexNAc(a1-3)dHex(a1-2)Gal") == "dHexNAc(a1-3)Fuc(a1-2)Gal"  # a dHexNAc stays one, only a dHex is Fuc in animals
    assert max_specify_glycan("Fuc(a1-?)Gal(b1-4)Glc",
                              species = "Homo sapiens") == "Fuc(a1-2)Gal(b1-4)Glc"  # species written with a space
    assert max_specify_glycan("GlcNAc(b1-?)GlcNAc(b1-2)Man(b1-4)GlcNAc(b1-?)GlcNAc") == "GlcNAc(b1-?)GlcNAc(b1-2)Man(b1-4)GlcNAc(b1-4)GlcNAc"  # only the core chitobiose is b1-4
    with pytest.raises(ValueError, match = "not in df_species"):
        max_specify_glycan("Gal", species = "Not_a_species")


def test_unwrap():
    # Test nested list flattening
    nested = [[1, 2], [3, 4], [5, 6]]
    assert unwrap(nested) == [1, 2, 3, 4, 5, 6]
    # Test with strings
    nested_str = [['a', 'b'], ['c', 'd']]
    assert unwrap(nested_str) == ['a', 'b', 'c', 'd']
    # Test empty lists
    assert unwrap([[], []]) == []
    # Test single-level list
    assert unwrap([[1, 2, 3]]) == [1, 2, 3]


def test_find_nth():
    # Test basic string search
    assert find_nth("abcabc", "abc", 1) == 0
    assert find_nth("abcabc", "abc", 2) == 3
    # Test when pattern doesn't exist
    assert find_nth("abcabc", "xyz", 1) == -1
    # Test when n is too large
    assert find_nth("abcabc", "abc", 3) == -1
    # Test with glycan-like string
    glycan = "Gal(b1-4)Gal(b1-4)GlcNAc"
    assert find_nth(glycan, "Gal", 1) == 0
    assert find_nth(glycan, "Gal", 2) == 9


def test_find_nth_reverse():
    # Test basic reverse search
    assert find_nth_reverse("abcabc", "abc", 1) == 3
    assert find_nth_reverse("abcabc", "abc", 2) == 0
    # Test with ignore_branches=True
    glycan = "Gal(b1-4)[Fuc(a1-3)]GlcNAc"
    assert find_nth_reverse(glycan, "Gal", 1, ignore_branches=True) == 0
    # Test with nested branches
    glycan = "Neu5Ac(a2-3)[Neu5Ac(a2-6)[Gal(b1-3)]Gal(b1-4)]GlcNAc"
    assert find_nth_reverse(glycan, "Gal", 2, ignore_branches=True) == 26
    # Test missing
    assert find_nth_reverse("hello", "j", 1) == -1
    assert find_nth_reverse("Gal(b1-4)[Fuc(a1-3)]GlcNAc", "GlcNAc", 1, ignore_branches = True) == 9
    assert find_nth_reverse("Neu5Ac(a2-3)[Gal(b1-3)[Fuc(a1-4)]GlcNAc(b1-3)]Gal", "Gal", 1, ignore_branches = True) == 12


def test_remove_unmatched_brackets():
    # Test balanced brackets
    assert remove_unmatched_brackets("[abc]") == "[abc]"
    # Test unmatched opening bracket
    assert remove_unmatched_brackets("[abc") == "abc"
    # Test unmatched closing bracket
    assert remove_unmatched_brackets("abc]") == "abc"
    # Test nested brackets
    assert remove_unmatched_brackets("[a[bc]]") == "[a[bc]]"
    # Test glycan-like string
    glycan = "Gal(b1-4)[Fuc(a1-3]GlcNAc"  # Missing closing bracket
    result = remove_unmatched_brackets(glycan)
    assert result.count('[') == result.count(']')


def test_hashable_dict():
    # Test __hash__
    d1 = HashableDict({'a': 1, 'b': 2})
    d2 = HashableDict({'b': 2, 'a': 1})
    assert hash(d1) == hash(d2)  # Tests hash() and sorted items
    # Test __eq__
    assert d1 == d2  # Same content, different order
    d3 = {'a': 1, 'b': 2}
    assert not isinstance(d3, HashableDict)
    assert d1.__eq__(d3) is False


def test_parse_lines():
    test_list = ["""3FL
DSLNT
6SL
3SL
DSL
3SLN
pLNH
LNFP-I
LNT
LNnT
"""]
    assert parse_lines(test_list) == ['3FL', 'DSLNT', '6SL', '3SL', 'DSL', '3SLN', 'pLNH', 'LNFP-I', 'LNT', 'LNnT']

def test_reindex():
    # Create test dataframes
    df_old = pd.DataFrame({
        'id': ['a', 'b', 'c'],
        'value': [1, 2, 3]
    })
    df_new = pd.DataFrame({
        'id': ['c', 'a', 'b']
    })
    # Test reindexing
    result = reindex(df_new, df_old, 'value', 'id', 'id')
    assert result == [3, 1, 2]
    df_old = pd.DataFrame({
        'id2': ['a', 'b', 'c'],
        'value': [1, 2, 3]
    })
    result = reindex(df_new, df_old, 'value', 'id2', 'id')
    with pytest.raises(KeyError):
        reindex(pd.DataFrame({'id': ['a', 'zzz']}), df_old, 'value', 'id2', 'id')
    edges = [(1, 2), (3, 2), (4, 5)]
    assert share_neighbor(edges, 1, 3)
    assert not share_neighbor(edges, 1, 5)


def test_stringify_dict():
    # Test basic dictionary
    d = {'a': 1, 'b': 2, 'c': 3}
    assert stringify_dict(d) == 'a1b2c3'
    # Test empty dictionary
    assert stringify_dict({}) == ''
    # Test dictionary with various types
    d = {'Hex': 5, 'HexNAc': 4, 'Neu5Ac': 2}
    result = stringify_dict(d)
    assert isinstance(result, str)
    assert 'Hex5' in result


def test_replace_every_second():
    # Test basic replacement
    assert replace_every_second("aaa", "a", "b") == "aba"
    # Test with mixed characters
    assert replace_every_second("ababa", "a", "c") == "abcba"
    # Test empty string
    assert replace_every_second("", "a", "b") == ""
    # Test no matches
    assert replace_every_second("xyz", "a", "b") == "xyz"


def test_multireplace():
    # Test basic replacements
    replacements = {'a': 'x', 'b': 'y'}
    assert multireplace("abc", replacements) == "xyc"
    # Test glycan-specific replacements
    replacements = {'Nac': 'NAc', 'AC': 'Ac'}
    assert multireplace("GlcNac", replacements) == "GlcNAc"
    # Test empty string
    assert multireplace("", {'a': 'b'}) == ""
    # Test no matches
    assert multireplace("xyz", {'a': 'b'}) == "xyz"


def test_strip_suffixes():
    # Test numerical suffixes
    cols = ['name.1', 'value.2', 'data.10']
    assert strip_suffixes(cols) == ['name', 'value', 'data']
    # Test mixed columns
    cols = ['name.1', 'value', 'data.10']
    assert strip_suffixes(cols) == ['name', 'value', 'data']
    # Test no suffixes
    cols = ['name', 'value', 'data']
    assert strip_suffixes(cols) == ['name', 'value', 'data']


def test_build_custom_df():
    # Create test DataFrame
    df = pd.DataFrame({
        'glycan': ['Gal', 'GlcNAc'],
        'Species': [['Human', 'Mouse'], ['Mouse']],
        'Genus': [['Homo', 'Mus'], ['Mus']],
        'Family': [['Hominidae', 'Muridae'], ['Muridae']],
        'Order': [['Primates', 'Rodentia'], ['Rodentia']],
        'Class': [['Mammalia', 'Mammalia'], ['Mammalia']],
        'Phylum': [['Chordata', 'Chordata'], ['Chordata']],
        'Kingdom': [['Animalia', 'Animalia'], ['Animalia']],
        'Domain': [['Eukaryota', 'Eukaryota'], ['Eukaryota']],
        'ref': [['ref1', 'ref2'], ['ref3']]
    })
    # Test df_species creation
    result = build_custom_df(df, 'df_species')
    assert len(result) > len(df)  # Should expand due to explode
    assert 'glycan' in result.columns
    assert 'Species' in result.columns
    assert len(df_species[df_species.Genus=='Diceros'].glyco_filter("Neu5Ac(a2-3)[GalNAc(b1-4)]Gal", min_count=2)) > 0
    assert len(GlycoDataFrame(df).meta_filter(Order = "Primates")) > 0
    try:
        result = build_custom_df(df, "wrong")
        return False
    except:
        pass


def test_dataframe_serializer():
    # Create test DataFrame with various types
    df = pd.DataFrame({
        'strings': ['a', 'b', 'c'],
        'lists': [[1, 2], [3, 4], [5, 6]],
        'dicts': [{'x': 1}, {'y': 2}, {'z': 3}],
        'nulls': [None, pd.NA, None],
        'stringified_lists': ["['d', 'e', 'f']", "['d2', 'e2', 'f2']", "['d3', 'e3', 'f3']"],
        'stringified_dicts': ["{'Hex': 1, 'HexNAc': 1}", "{'Hex: 2'}", "{'Neu5Ac': 1}"]
    })
    # Test serialization and deserialization
    serializer = DataFrameSerializer()
    # Test full cycle
    with pytest.raises(Exception):  # Should fail without proper file path
        serializer.serialize(df, "")
    # Test cell serialization
    cell = serializer._serialize_cell([1, 2, 3])
    assert cell['type'] == 'list'
    assert cell['value'] == ['1', '2', '3']
    # Test cell deserialization
    cell_data = {'type': 'list', 'value': ['1', '2', '3']}
    result = serializer._deserialize_cell(cell_data)
    assert result == ['1', '2', '3']
    serializer.serialize(df, "test.json")
    df2 = serializer.deserialize("test.json")
    assert isinstance(df2["stringified_lists"].tolist()[0], list)
    assert isinstance(df2["stringified_dicts"].tolist()[0], dict)
    s = DataFrameSerializer()
    # string-like-list that fails literal_eval → falls through to primitive
    assert s._serialize_cell("[not a list]")['type'] == 'primitive'
    # string-like-dict with str→list values → str_list_dict
    assert s._serialize_cell("{'a': [1, 2], 'b': [3, 4]}")['type'] == 'str_list_dict'
    # string-like-dict with str→str values → dict; bad dict string → primitive
    assert s._serialize_cell("{'a': 'x', 'b': 'y'}")['type'] == 'dict'
    assert s._serialize_cell("{not: a dict}")['type'] == 'primitive'
    # actual dict with str→list values → str_list_dict
    assert s._serialize_cell({'a': [1, 2], 'b': [3, 4]})['type'] == 'str_list_dict'
    # actual dict with str→str values → generic dict
    assert s._serialize_cell({'a': 'x', 'b': 'y'})['type'] == 'dict'
    # deserializing a 'dict'-type cell returns its value directly
    assert s._deserialize_cell({'type': 'dict', 'value': {'a': 'b'}}) == {'a': 'b'}


def test_glycan_binding():
    assert len(glycan_binding) > 0
    # a repeated header would be read as 'glycan.1' and split that glycan's measurements across two columns
    cols = [c for c in glycan_binding.columns if c not in ('target', 'protein')]
    assert len(set(cols)) == len(cols) and not [c for c in cols if re.search(r'\.\d+$', str(c))]
    assert not [c for c in cols if 'Xlu' in c] and not df_glycan.glycan.str.contains('Xlu').any()  # xylulose is Xul in every table


def test_remote_dataset(tmp_path, monkeypatch):
    import hashlib
    from glycowork.glycan_data import loader as gw_loader
    # datasets above 5 MB come from HuggingFace on first use; a local folder stands in for the hub
    hub, cache, name = tmp_path / 'hub', tmp_path / 'cache', 'glycoproteomics_toy_remote_N.csv.xz'
    hub.mkdir()
    pd.DataFrame({'ID': ['P01857_180_H5N4F1'], 'tumor_1': [1.5]}).to_csv(hub / name, index = False, compression = 'xz')
    monkeypatch.setattr(gw_loader, 'HF_DATASETS', hub.as_uri() + '/')
    monkeypatch.setitem(gw_loader.REMOTE_DATASETS, name, hashlib.sha256((hub / name).read_bytes()).hexdigest())
    monkeypatch.setenv('GLYCOWORK_CACHE', str(cache))
    gp = LazyLoader("glycowork", "glycan_data.datasets", prefix = 'glycoproteomics_')
    assert 'toy_remote_N' in dir(gp) and 'toy_remote_N' not in dir(LazyLoader("glycowork", "glycan_data.datasets"))
    assert gp.toy_remote_N.shape == (1, 2) and (cache / name).is_file()
    # a damaged cached copy is fetched again
    (cache / name).write_bytes(b'damaged')
    assert LazyLoader("glycowork", "glycan_data.datasets", prefix = 'glycoproteomics_').toy_remote_N.iloc[0, 1] == 1.5
    # a download that does not match its SHA-256 is rejected and leaves nothing behind
    (cache / name).unlink()
    monkeypatch.setitem(gw_loader.REMOTE_DATASETS, name, '0' * 64)
    with pytest.raises(OSError, match = 'SHA-256'):
        LazyLoader("glycowork", "glycan_data.datasets", prefix = 'glycoproteomics_').toy_remote_N
    assert not any(cache.iterdir())
    # no connection: a clear error, not a FileNotFoundError turned into AttributeError
    monkeypatch.setattr(gw_loader, 'HF_DATASETS', (tmp_path / 'nowhere').as_uri() + '/')
    with pytest.raises(OSError, match = 'internet connection'):
        LazyLoader("glycowork", "glycan_data.datasets", prefix = 'glycoproteomics_').toy_remote_N


def test_glycomics_data_loader():
    dir(glycomics_data_loader)
    assert len(glycomics_data_loader.mouse_brain_GSL_PMID38343116) > 0
    # contrasts.csv keys datasets with the loader prefix, datasets_metadata.csv without it
    d = glycomics_data_loader.human_gastric_O_PMC5762837
    assert d.name == 'human_gastric_O_PMC5762837' and d.provenance['doi'] and d._contrasts
    # filter() only ever returns datasets that are actually loadable, whatever datasets_metadata.csv lists
    o_glycans = glycomics_data_loader.filter(glycan_class = 'O')
    assert o_glycans and set(o_glycans).issubset(dir(glycomics_data_loader))
    assert 'human_gastric_O_PMC5762837' in o_glycans and len(getattr(glycomics_data_loader, o_glycans[0])) > 0
    assert set(o_glycans).issubset(glycomics_data_loader.filter(glycan_class = ['O', 'N']))  # a list of values is an OR
    assert glycomics_data_loader.filter(glycan_class = 'O', source_type = 'cell line') == sorted(set(o_glycans) & set(glycomics_data_loader.filter(source_type = 'cell line')))  # several columns are an AND
    assert glycomics_data_loader.filter(source_type = ' Primary Tissue ') == glycomics_data_loader.filter(source_type = 'primary tissue')  # case/whitespace-insensitive
    assert glycomics_data_loader.filter(species = lambda v: isinstance(v, str) and v.startswith('Mus'))  # callables see the raw value
    assert not set(lectin_array_data_loader.filter(glycan_class = 'O')) & set(o_glycans)  # a loader never returns another prefix's datasets
    with pytest.raises(KeyError):
        glycomics_data_loader.filter(not_a_column = 'x')
    with pytest.raises(AttributeError, match = r"prefix glycomics_$"):
        glycomics_data_loader.not_a_dataset
    # datasets above 1 MB ship as .csv.xz and load like any other
    assert 'mouse_tissues_N_PMID39930009' in dir(glycoproteomics_data_loader)
    assert glycoproteomics_data_loader.mouse_tissues_N_PMID39930009.shape == (38816, 19) and glycoproteomics_data_loader.mouse_tissues_N_PMID39930009._contrasts
    # per-sample metadata: the group, the subject of paired samples, and curated factors, with the reference level first
    m = glycomics_data_loader.human_keratinocyte_st3galko_N_PMID42275133.metadata
    assert list(m.columns) == ['group', 'ST3GAL1', 'ST3GAL2', 'ST3GAL3', 'ST3GAL4', 'ST3GAL5', 'ST3GAL6'] and list(m.index) == [c for c in glycomics_data_loader.human_keratinocyte_st3galko_N_PMID42275133.columns if c in m.index]
    assert (m.loc[m.group == 'ST3GAL1+2_KO', ['ST3GAL1', 'ST3GAL2']] == 'KO').all().all() and (m.loc[m.group == 'WT', 'ST3GAL1':] == 'WT').all().all()
    assert _design_matrix(m[m.group.isin(['WT', 'ST3GAL1_KO', 'ST3GAL2_KO', 'ST3GAL1+2_KO'])], '~ ST3GAL1 * ST3GAL2')['columns'] == ['Intercept', 'ST3GAL1[KO]', 'ST3GAL2[KO]', 'ST3GAL1[KO]:ST3GAL2[KO]']
    assert glycomics_data_loader.human_colorectal_butyrate_O_PMID36669592.metadata['day'].dtype.kind == 'i'  # numbers stay numeric
    m = glycomics_data_loader.human_colorectal_O_PMC9254241.metadata
    assert m.loc['C4', 'subject'] == m.loc['T4', 'subject'] == 'P4' and pd.isna(m.loc['ST4', 'subject'])  # nothing confirms the patient of an ST sample


def test_count_nested_brackets():
    # Basic cases
    assert count_nested_brackets('') == 0
    assert count_nested_brackets('[]') == 0
    assert count_nested_brackets('[a]') == 0
    assert count_nested_brackets('[[]]') == 1
    assert count_nested_brackets('[[][]]') == 2
    assert count_nested_brackets('[a][b]') == 0  # Parallel brackets don't count
    # Complex nested cases
    assert count_nested_brackets('[a[b][c]]') == 2
    assert count_nested_brackets('[a[b[c]]]') == 2
    assert count_nested_brackets('[a][b[c][d]]') == 2
    # Real glycan examples
    glycan1 = '[Neu5Ac(a2-3)Gal(b1-4)[Fuc(a1-3)]GlcNAc]'
    assert count_nested_brackets(glycan1) == 1
    glycan2 = '[a[b[c]][d[e]]]'
    assert count_nested_brackets(glycan2) == 4
    # Edge cases
    assert count_nested_brackets('[][][]') == 0
    assert count_nested_brackets('[[[][]]]') == 3


def test_real_glycan_structures():
    s1 = 'Neu5Ac(a2-3)Gal(b1-4)GlcNAc(b1-4)[Neu5Ac(a2-3)Gal(b1-4)[Fuc(a1-3)]GlcNAc(b1-2)]Man(a1-3)[Neu5Ac(a2-3)Gal(b1-4)[Fuc(a1-3)]GlcNAc(b1-2)[Neu5Ac(a2-3)Gal(b1-4)GlcNAc(b1-6)]Man(a1-6)][GlcNAc(b1-4)]Man(b1-4)GlcNAc(b1-4)[Fuc(a1-6)]GlcNAc'
    s2 = "Neu5Ac(a2-3)Gal(b1-4)[Fuc(a1-3)]GlcNAc(b1-2)[Neu5Ac(a2-3)Gal(b1-4)GlcNAc(b1-4)]Man(a1-3)[Neu5Ac(a2-3)Gal(b1-4)[Fuc(a1-3)]GlcNAc(b1-2)[Neu5Ac(a2-3)Gal(b1-4)GlcNAc(b1-6)]Man(a1-6)][GlcNAc(b1-4)]Man(b1-4)GlcNAc(b1-4)[Fuc(a1-6)]GlcNAc"
    # These should have different nested bracket counts
    assert count_nested_brackets(s1) != count_nested_brackets(s2)


def test_GlycoList():
    glycan_list = GlycoList(["Fuc(a1-2)Gal(b1-3/4)GlcNAc", None, "Neu5Ac(a2-3)Gal(b1-3)[Hex(b1-4)GlcNAc(b1-6)]GalNAc",
                             "Gal(b1-4)GlcNAc(b1-3)Gal(b1-4)GlcNAc", "Gal(b1-?)GlcNAc(b1-?)Gal(b1-?)GlcNAc"])
    assert glycan_list.index("Fuc(a1-2)Gal(b1-3)GlcNAc") == 0
    assert None not in glycan_list
    assert "Sia(a2-?)Gal(b1-3)[Gal(b1-4)GlcNAc(b1-6)]GalNAc" in glycan_list
    assert glycan_list.count("Gal(b1-4)GlcNAc(b1-3)Gal(b1-4)GlcNAc") == 2
    glycan_list.remove("Fuc(a1-2)Gal(b1-3)GlcNAc")
    assert len(glycan_list) == 4
    assert "Man(a1-2)Man" not in glycan_list
    with pytest.raises(ValueError):
        glycan_list.index("Man(a1-2)Man")
    with pytest.raises(ValueError):
        glycan_list.remove("Man(a1-2)Man")


def test_GlycoDataFrame():
    df = GlycoDataFrame(
      pd.DataFrame({'glycan': ['Gal(b1-4)GlcNAc', 'Fuc(a1-2)Gal'], 's1': [1.0, 2.0], 's2': [3.0, 4.0]}),
      contrasts={'s1': 'control', 's2': 'disease'}
    )
    assert df._glycan_col == 'glycan'
    assert isinstance(df.glycans, GlycoList)
    assert list(df.glycans) == ['Gal(b1-4)GlcNAc', 'Fuc(a1-2)Gal']
    assert list(df.abundance.columns) == ['s1', 's2']
    g = df.groups
    assert 'control' in g.mapping and 'disease' in g.mapping
    assert 'control' in repr(g) and 'disease' in repr(g)
    assert df.group1.name == 'control' and list(df.group1) == ['s1']
    assert df.group2.name == 'disease' and list(df.group2) == ['s2']
    # No contrasts
    df2 = GlycoDataFrame(pd.DataFrame({'glycan': ['Gal'], 's1': [1.0]}))
    assert df2.groups.mapping == {}
    assert df2.group1.name == '' and df2.group2.name == ''
    # Index-based glycan detection
    df3 = GlycoDataFrame(pd.DataFrame({'a': [1.0]}, index=['Gal(b1-4)GlcNAc']))
    assert list(df3.glycans) == ['Gal(b1-4)GlcNAc']
    assert list(df3.abundance.columns) == ['a']
    # Fallback to first column
    df4 = GlycoDataFrame(pd.DataFrame({'col1': ['x'], 'col2': [1.0]}))
    assert list(df4.glycans) == ['x']
    assert list(df4.abundance.columns) == ['col2']
    # Constructor preserves metadata
    assert isinstance(df.iloc[:1], GlycoDataFrame)
    # NamedGroup repr
    ng = NamedGroup('ctrl', ['s1', 's2'])
    assert 'ctrl' in repr(ng)
    # Paired property
    df_paired = GlycoDataFrame(
        pd.DataFrame({'glycan': ['Gal'], 's1': [1.0], 's2': [2.0]}),
        contrasts = {'s1': 'control', 's2': 'disease'}, paired = True, name = "test_df"
    )
    assert df_paired.paired is True
    assert df_paired.iloc[:1].paired is True  # preserved through slicing
    # Defaults to False
    assert df.paired is False
    assert df2.paired is False
    assert df_paired.name == "test_df"
    assert df_paired.iloc[:1].name == "test_df"  # preserved through slicing
    # Per-sample metadata covers the samples among the columns, in their order
    meta = pd.DataFrame({'group': ['disease', 'control'], 'age': [50, 60]}, index = pd.Index(['s2', 's1'], name = 'sample'))
    df_meta = GlycoDataFrame(pd.DataFrame({'glycan': ['Gal'], 's1': [1.0], 's2': [2.0]}), metadata = meta)
    assert list(df_meta.metadata.index) == ['s1', 's2'] and list(df_meta[['glycan', 's2']].metadata.index) == ['s2']
    assert df_meta.iloc[:1].metadata.shape == (2, 2) and df.metadata.empty
    # A motif name resolves to its sequence and termini spec
    df_motif = GlycoDataFrame(
        pd.DataFrame({'glycan': ['Gal(b1-4)[Fuc(a1-3)]GlcNAc', 'Man(a1-3)Man'], 's1': [1.0, 2.0]}))
    assert list(df_motif.glyco_filter('LewisX').glycans) == ['Gal(b1-4)[Fuc(a1-3)]GlcNAc']
    assert list(df_motif.glyco_filter('rHex-HexNAc').glycans) == list(df_motif.glyco_filter('rGalb4-[Fuc|GlcNAc]').glycans) == ['Gal(b1-4)[Fuc(a1-3)]GlcNAc']
    with pytest.raises(ValueError):  # a misspelled motif name is neither a motif nor a glycan
        df_motif.glyco_filter('LewisXX')
    # Transposed layout: samples as rows, glycans as columns
    df_t = GlycoDataFrame(pd.DataFrame([[1.0, 2.0], [3.0, 4.0]], index = ['s1', 's2'], columns = ['Gal(b1-4)GlcNAc', 'Fuc(a1-2)Gal']))
    assert list(df_t.glycans) == ['Gal(b1-4)GlcNAc', 'Fuc(a1-2)Gal']
    assert list(df_t.abundance.index) == ['Gal(b1-4)GlcNAc', 'Fuc(a1-2)Gal'] and list(df_t.abundance.columns) == ['s1', 's2']
    df_dup = GlycoDataFrame(pd.DataFrame([[1.0, 2.0, 5.0], [3.0, 4.0, 6.0]], index = ['s1', 's2'], columns = ['Gal(b1-4)GlcNAc', 'Fuc(a1-2)Gal', 'Gal(b1-4)GlcNAc']))
    assert list(df_dup.abundance.index) == list(df_dup.glycans) == ['Gal(b1-4)GlcNAc', 'Fuc(a1-2)Gal', 'Gal(b1-4)GlcNAc']  # a duplicated glycan column stays one row per copy
    filtered = df_t.glyco_filter('Fuc(a1-2)Gal')
    assert list(filtered.columns) == ['Fuc(a1-2)Gal'] and list(filtered.index) == ['s1', 's2']  # the glycan columns are filtered, not the sample rows
    # Glycans in the index keep their labels through glyco_filter
    df5 = GlycoDataFrame(pd.DataFrame({'a': [1.0, 2.0]}, index = ['Gal(b1-4)GlcNAc', 'Fuc(a1-2)Gal']))
    assert list(df5.glyco_filter('Fuc(a1-2)Gal').index) == ['Fuc(a1-2)Gal']
    df5.name = 'renamed'  # pandas assigns .name to every group in groupby.apply
    assert df5.name == 'renamed'


def test_cohen_d():
    # Test with clearly different groups
    group1 = [1, 2, 3, 4, 5]
    group2 = [6, 7, 8, 9, 10]
    d, _ = cohen_d(group1, group2)
    assert d < 0  # Effect size should be negative (group1 < group2)
    # Test with paired samples
    d, _ = cohen_d(group1, group2, paired=True)
    assert d < 0  # Should still be negative
    # Test with identical groups
    d, _ = cohen_d(group1, group1)
    assert abs(d) < 1e-10  # Effect size should be approximately 0
    # Both groups constant: the effect is unbounded, which the 1e-6 SD floor reported as the mean difference x 1e6
    assert cohen_d([2, 2], [3, 3, 3]) == (-np.inf, 0.0) and cohen_d([2, 2], [2, 2, 2]) == (0.0, 0.0)
    # SDs below 1e-6 are floating-point noise (a site's only glycoform has CLR 0 +- 1e-16), and one constant group next to a varying one is not degenerate
    d, _ = cohen_d(np.array([[0, 1e-16, 0], [0.5, 0.2, 0.3]]), np.array([[0, 0, -1e-16], [0, 0, 0]]))
    assert d[0] == 0 and np.isfinite(d[1]) and d[1] > 0
    assert cohen_d([1, 2, 3], [1 + 1e-12, 2 + 1e-12, 3 + 1e-12], paired = True)[0] == 0


def test_mahalanobis_distance():
    # Test with 2D data
    x = np.array([[1, 2], [3, 4], [5, 6]])
    y = np.array([[7, 8], [9, 10], [11, 12]])
    dist = mahalanobis_distance(x, y)
    assert dist > 0  # Distance should be positive
    dist = mahalanobis_distance(pd.DataFrame(x), pd.DataFrame(y))
    # Test with paired data
    dist_paired = mahalanobis_distance(x, y, paired=True)
    assert dist_paired >= 0  # Should still be positive


def test_mahalanobis_variance():
    # Create simple test data
    x = np.array([[1, 2, 3], [4, 5, 6]]).T  # 3 samples, 2 features
    y = np.array([[2, 3, 4], [5, 6, 7]]).T  # 3 samples, 2 features
    # Call the function
    variance = mahalanobis_variance(x, y, paired=False)
    # Check that the output is a float
    assert isinstance(variance, float)
    # Check that the variance is non-negative
    assert variance >= 0
    # Check that the function works with paired=True as well
    assert mahalanobis_variance(x, y, random_state = 1) == mahalanobis_variance(x, y, random_state = 1)
    variance_paired = mahalanobis_variance(x, y, paired = True)
    assert isinstance(variance_paired, float)
    assert variance_paired >= 0


def test_variance_stabilization():
    # Create test data
    data = pd.DataFrame({
        'sample1': [1, 2, 3],
        'sample2': [4, 5, 6],
        'sample3': [7, 8, 9]
    })
    # Test global normalization
    result = variance_stabilization(data)
    assert (result.std() - 1).abs().mean() < 0.1  # Should have ~unit variance
    # Test group-specific normalization
    groups = [['sample1', 'sample2'], ['sample3']]
    result = variance_stabilization(data, groups)
    assert result.shape == data.shape


def test_biodiversity_metrics():
    # Test data
    counts = np.array([10, 20, 30, 40])
    # Test sequence richness
    assert sequence_richness(counts) == 4
    assert sequence_richness(np.array([1, 0, 3, 0])) == 2
    # Test Shannon diversity
    shannon = shannon_diversity_index(counts)
    assert 0 <= shannon <= np.log(len(counts))
    # Test Simpson diversity
    simpson = simpson_diversity_index(counts)
    assert 0 <= simpson <= 1
    # A sample with nothing measured has no defined diversity and is reported as 0
    with pytest.warns(UserWarning):
        assert shannon_diversity_index(np.array([0, 0, 0, 0])) == 0.0
    with pytest.warns(UserWarning):
        assert simpson_diversity_index(np.array([0, 0, 0, 0])) == 0.0


def test_get_equivalence_test():
    # Test data
    group1 = np.array([1, 2, 3, 4, 5])
    group2 = np.array([1.1, 2.1, 3.1, 4.1, 5.1])
    # Test unpaired
    p_val = get_equivalence_test(group1, group2)
    assert 0 <= p_val <= 1
    # Test paired
    p_val_paired = get_equivalence_test(group1, group2, paired=True)
    assert 0 <= p_val_paired <= 1


def test_equivalence_test_takes_the_scale_uncertainty():
    from scipy.stats import t as t_dist
    rng = np.random.default_rng(0)
    a, b = rng.normal(0, 1, (3, 300)), rng.normal(0, 1, (3, 300))
    pooled = (a.var(axis = 1, ddof = 1) + b.var(axis = 1, ddof = 1)) / 2
    m, delta, se = a.mean(axis = 1) - b.mean(axis = 1), 0.2 * np.sqrt(pooled), np.sqrt((pooled + 0.04) * 2 / 300)
    assert np.allclose(get_equivalence_test(a, b, scale_var = 0.04), np.maximum(t_dist.sf((m + delta) / se, 598), t_dist.cdf((m - delta) / se, 598)))
    d = a - b
    se = np.sqrt((d.var(axis = 1, ddof = 1) + 0.08) / 300)
    assert np.allclose(get_equivalence_test(a, b, paired = True, scale_var = 0.04), np.maximum(t_dist.sf((d.mean(axis = 1) + delta) / se, 299), t_dist.cdf((d.mean(axis = 1) - delta) / se, 299)))
    assert (get_equivalence_test(a, b, scale_var = 0.04) > get_equivalence_test(a, b)).all()
    samples = ['a1', 'a2', 'a3', 'a4', 'b1', 'b2', 'b3', 'b4']
    frame = pd.DataFrame([[16, 19, 16, 18, 19, 21, 19, 21], [23, 23, 22, 21, 22, 24, 21, 22], [13, 12, 11, 11, 15, 16, 16, 14], [14, 13, 15, 13, 22, 20, 21, 22]], columns = samples)
    frame.insert(0, 'glycan', ['Gal(b1-3)GalNAc', 'Neu5Ac(a2-3)Gal(b1-3)GalNAc', 'Gal(b1-3)[Neu5Ac(a2-6)]GalNAc', 'Neu5Ac(a2-3)Gal(b1-3)[Neu5Ac(a2-6)]GalNAc'])
    wide, narrow = (get_differential_expression(frame, group1 = samples[:4], group2 = samples[4:], gamma = g).set_index('Glycan')['Equivalence p-val'] for g in (0.3, 0.0))
    assert np.allclose(wide.loc[frame.glycan], 0.880896, atol = 1e-6) and np.allclose(narrow.loc[frame.glycan], [0.804556, 1, 0.804556, 1], atol = 1e-6)  # gamma widens the SE of every TOST


def test_hotellings_t2():
    # Create multivariate test data
    group1 = np.array([[1, 2], [3, 4], [5, 6]])
    group2 = np.array([[7, 8], [9, 10], [11, 12]])
    # Test unpaired
    F_stat, p_val = hotellings_t2(group1, group2)
    assert F_stat >= 0
    assert 0 <= p_val <= 1
    # Test paired
    rng = np.random.default_rng(0)
    a = rng.normal(0, 1, (20, 3))
    b = a + np.array([2.0, 2.0, 2.0])
    a_before = a.copy()
    _, p = hotellings_t2(a, b, paired = True)
    assert p < 0.05
    assert np.array_equal(a, a_before)


def test_omega_squared():
    # Create test data
    data = np.array([1, 2, 3, 4, 5, 6, 7, 8])
    groups = ['A', 'A', 'A', 'A', 'B', 'B', 'B', 'B']
    # Calculate effect size
    omega_sq = omega_squared(data, groups)
    assert -1 <= omega_sq <= 1  # Omega squared should be between -1 and 1
    with pytest.raises(ValueError):  # one label per sample
        omega_squared(data, ['A', 'A', 'B', 'B'])
    with pytest.raises(ValueError):  # no within-group variance to compare against
        omega_squared(np.array([1.0, 2.0]), ['A', 'B'])
    with warnings.catch_warnings():
        warnings.simplefilter('error')  # a feature without any variance has no effect, not 0 / 0
        assert omega_squared(np.zeros(8), groups) == 0


def test_anosim():
    # Create test distance matrix
    dist_matrix = pd.DataFrame([
        [0, 1, 2, 3],
        [1, 0, 2, 3],
        [2, 2, 0, 1],
        [3, 3, 1, 0]
    ])
    group_labels = ['A', 'A', 'B', 'B']
    # Test ANOSIM
    R, p_val = anosim(dist_matrix, group_labels)
    assert -1 <= R <= 1  # R should be between -1 and 1
    assert 0 <= p_val <= 1
    with pytest.raises(ValueError):  # one label per sample
        anosim(dist_matrix, ['A', 'A', 'B'])
    with pytest.raises(ValueError):  # no group with more than one sample
        anosim(dist_matrix, ['A', 'B', 'C', 'D'])


def test_alpha_biodiversity_stats():
    # Create test data
    distances = pd.DataFrame([1.0, 2.0, 1.5, 2.5])
    group_labels = ['A', 'A', 'B', 'B']
    # Test statistics
    result = alpha_biodiversity_stats(distances, group_labels)
    if result:  # Will be None if groups have only 1 sample
        F_stat, p_val = result
        assert F_stat >= 0
        assert 0 <= p_val <= 1


def test_permanova_with_permutation():
    # Create test distance matrix
    dist_matrix = pd.DataFrame([
        [0, 1, 2, 3],
        [1, 0, 2, 3],
        [2, 2, 0, 1],
        [3, 3, 1, 0]
    ])
    group_labels = ['A', 'A', 'B', 'B']
    # Test PERMANOVA
    F_stat, p_val = permanova_with_permutation(dist_matrix, group_labels, permutations=99)
    assert F_stat >= 0
    assert 0 <= p_val <= 1


def test_clr_transformation():
    # Create test data
    data = pd.DataFrame({
        'sample1': [1, 2, 3],
        'sample2': [4, 5, 6],
        'sample3': [7, 8, 9]
    })
    group1 = ['sample1', 'sample2']
    group2 = ['sample3']
    # Test CLR transformation
    result = clr_transformation(data, group1, group2)
    assert result.shape == data.shape
    # Test with scale model
    result_scaled = clr_transformation(data, group1, group2, custom_scale=2.0)
    assert result_scaled.shape == data.shape
    # Test robustness to the glycan column still being present
    data_with_glycans = data.copy()
    data_with_glycans.insert(0, 'glycan', ['Gal(b1-4)Glc', 'Gal(b1-4)GlcNAc', 'Man(a1-3)Man'])
    result_kept = clr_transformation(data_with_glycans, group1, group2, gamma=0)
    assert list(result_kept.columns) == list(data_with_glycans.columns)
    assert result_kept['glycan'].tolist() == data_with_glycans['glycan'].tolist()
    pd.testing.assert_frame_equal(result_kept.iloc[:, 1:], clr_transformation(data, group1, group2, gamma=0))
    # Glycan column in the group lists is ignored rather than transformed
    result_grouped = clr_transformation(data_with_glycans, ['glycan'] + group1, group2, random_state=42)
    assert result_grouped['glycan'].tolist() == data_with_glycans['glycan'].tolist()
    assert result_grouped.iloc[:, 1:].to_numpy().dtype.kind == 'f'


def test_alr_transformation():
    # Create test data
    data = pd.DataFrame({
        'sample1': [1, 2, 3],
        'sample2': [4, 5, 6],
        'sample3': [7, 8, 9]
    })
    group1 = ['sample1', 'sample2']
    group2 = ['sample3']
    # Test ALR transformation
    result = alr_transformation(data, 0, group1, group2)
    assert result.shape[0] == data.shape[0] - 1  # One fewer row due to reference
    # Test with scale model
    result_scaled = alr_transformation(data, 0, group1, group2, custom_scale=2.0)
    assert result_scaled.shape[0] == data.shape[0] - 1
    data.columns = ['1_control', '2_control', '3_disease']
    result_scaled = alr_transformation(data, 0, ['1_control', '2_control', '3_disease'], [], custom_scale={'control':2.0, 'disease':1.0})


def test_get_procrustes_scores():
    # Create test data
    data = pd.DataFrame({
        'glycan': ['Gal', 'GlcNAc', 'Man'],
        'sample1': [1, 2, 3],
        'sample2': [4, 5, 6],
        'sample3': [7, 8, 9],
        'sample4': [10, 11, 12]
    })
    group1 = ['sample1', 'sample2']
    group2 = ['sample3', 'sample4']
    # Test Procrustes analysis
    scores, corr, var = get_procrustes_scores(data, group1, group2)
    assert len(scores) == len(corr) == len(var) == data.shape[0]
    scores, corr, var = get_procrustes_scores(data, [1, 2], [3, 4])
    scores, corr, var = get_procrustes_scores(data, group1, group2, paired=True)


def test_get_additive_logratio_transformation():
    # Create test data
    data = pd.DataFrame({
        'glycan': ['Gal', 'GlcNAc', 'Man'],
        'sample1': [1, 2, 3],
        'sample2': [4, 5, 6],
        'sample3': [7, 8, 9],
        'sample4': [10, 11, 12]
    })
    group1 = ['sample1', 'sample2']
    group2 = ['sample3', 'sample4']
    # Test ALR transformation with reference selection
    result = get_additive_logratio_transformation(data, group1, group2)
    assert 'glycan' in result.columns
    # Column indices are as good as column names
    assert get_additive_logratio_transformation(data, [1, 2], [3, 4], random_state = 0).equals(
        get_additive_logratio_transformation(data, group1, group2, random_state = 0))
    # A zero left by impute = False gets the 1e-7 floor instead of an -inf that crashed the Procrustes search
    zeros = data.assign(sample1 = [0, 2, 3])
    assert np.isfinite(get_additive_logratio_transformation(zeros, group1, group2, random_state = 0).iloc[:, 1:].values).all()
    assert get_additive_logratio_transformation(zeros, group1, group2, random_state = 0).equals(
        get_additive_logratio_transformation(zeros.assign(sample1 = [1e-7, 2, 3]), group1, group2, random_state = 0))


def test_bayes_factor_functions():
    # Test get_BF
    bf = get_BF(n=20, p=0.05)
    assert bf > 0
    bf = get_BF(n=20, p=0.05, method="balanced")
    # Test get_alphaN
    alpha = get_alphaN(n=20)
    assert 0 < alpha < 1
    alpha = get_alphaN(n=20, method="balanced")


def test_bayes_factor_invalid_method():
    with pytest.raises(ValueError):
        get_BF(20, 0.05, method='nonsense')
    with pytest.raises(ValueError):
        get_alphaN(20, method='nonsense')


def test_pi0_tst():
    # Create test p-values
    p_values = np.array([0.01, 0.02, 0.03, 0.5, 0.6, 0.7, 0.8, 0.9])
    # Test pi0 estimation
    pi0 = pi0_tst(p_values)
    assert 0 <= pi0 <= 1


def test_tst_grouped_benjamini_hochberg():
    # Create test data
    identifiers = {
        'group1': ['g1', 'g2'],
        'group2': ['g3', 'g4']
    }
    p_values = {
        'group1': [0.01, 0.02],
        'group2': [0.03, 0.04]
    }
    # Test correction
    adj_pvals, sig_dict = TST_grouped_benjamini_hochberg(identifiers, p_values, 0.05)
    assert len(adj_pvals) == len(sig_dict) == 4
    assert all(0 <= p <= 1 for p in adj_pvals.values())
    assert all(isinstance(s, bool) for s in sig_dict.values())
    # A family whose stage 1 rejects 3 of 4 gets π0 = 0.3 (its floor): its q-values are weighted by it, and 0.12 stays insignificant at 0.075, which
    # the old threshold of alpha / π0 = 0.25 next to a reported 0.12 called significant
    adj, sig = TST_grouped_benjamini_hochberg({'f': ['a', 'b', 'c', 'd']}, {'f': [0.001, 0.002, 0.003, 0.12]}, 0.075)
    assert np.allclose([adj[k] for k in 'abcd'], [0.0012, 0.002, 0.003, 0.12]) and [sig[k] for k in 'abcd'] == [True, True, True, False]
    assert all(sig[k] == (adj[k] < 0.075) for k in 'abcd')


def test_compare_inter_vs_intra_group():
    # Create test data
    cohort_a = pd.DataFrame({
        'sample1': [1, 2, 3],
        'sample2': [4, 5, 6]
    })
    cohort_b = pd.DataFrame({
        'sample3': [7, 8, 9],
        'sample4': [10, 11, 12]
    })
    glycans = ['Gal', 'GlcNAc', 'Man']
    grouped_glycans = {'group1': ['Gal'], 'group2': ['GlcNAc', 'Man']}
    # Test correlation analysis
    intra, inter = compare_inter_vs_intra_group(cohort_b, cohort_a, glycans, grouped_glycans)
    assert -1 <= intra <= 1
    assert -1 <= inter <= 1
    intra, inter = compare_inter_vs_intra_group(cohort_b, cohort_a, glycans, grouped_glycans, paired=True)


def test_correct_multiple_testing(capsys):
    # Create test p-values
    p_values = [0.01, 0.02, 0.03, 0.04, 0.05]
    # Test correction
    corrected_pvals, significance = correct_multiple_testing(p_values, 0.05)
    assert len(corrected_pvals) == len(significance) == len(p_values)
    assert all(0 <= p <= 1 for p in corrected_pvals)
    assert all(isinstance(s, bool) for s in significance)
    assert all(correct_multiple_testing([0.01] * 20, 0.05)[1]) and 'inflation' in capsys.readouterr().out
    assert all(correct_multiple_testing([0.01] * 9, 0.05)[1]) and 'inflation' not in capsys.readouterr().out
    corrected_pvals, significance = correct_multiple_testing([], 0.05)
    assert len(corrected_pvals) == 0
    # two-stage adjusted p-values are calibrated to alpha and must track it; one-stage must not
    p_mixed = [0.001, 0.008, 0.02, 0.04, 0.2, 0.3, 0.5, 0.6, 0.8, 0.9]
    tight = correct_multiple_testing(p_mixed, 0.05)[0]
    loose = correct_multiple_testing(p_mixed, 0.2)[0]
    assert np.allclose(tight[:4], [0.008, 0.032, 0.053333, 0.08])
    assert np.allclose(loose[:4], [0.006, 0.024, 0.04, 0.06])
    assert np.allclose(correct_multiple_testing(p_mixed, 0.05, correction_method = "one-stage")[0],
                       correct_multiple_testing(p_mixed, 0.2, correction_method = "one-stage")[0])


def test_partial_corr():
    # Create test data
    x = np.array([1, 2, 3, 4, 5])
    y = np.array([2, 4, 6, 8, 10])
    controls = np.array([[1, 2, 3, 4, 5], [2, 3, 4, 5, 6]]).T
    # Test partial correlation
    corr, p_val = partial_corr(x, y, controls)
    assert -1 <= corr <= 1
    assert 0 <= p_val <= 1
    corr, p_val = partial_corr(x, y, np.empty(shape=(0,0)))
    # each control costs a degree of freedom: the null stays near alpha with correlated controls
    rng = np.random.default_rng(0)
    pvals = []
    for _ in range(600):
        C = rng.normal(size = (20, 6))
        pvals.append(partial_corr(C @ np.full(6, 0.3) + rng.normal(size = 20) * 0.7, C @ np.full(6, 0.3) + rng.normal(size = 20) * 0.7, C)[1])
    assert np.mean(np.array(pvals) < 0.05) < 0.08
    # residuals of six samples in the same order are 2 of 120 orders of the five a control leaves, not p = 0
    ramp = np.arange(6.0)
    assert partial_corr(ramp, 2 * ramp + 1, np.array([[1.0], [-1], [1], [-1], [1], [-1]])) == pytest.approx((1, 2 / 120))


def test_spearman_pvals_of_constant_features_and_tails():
    from math import factorial
    from scipy.special import stdtr
    from glycowork.glycan_data.stats import _spearman_pvals
    assert np.isnan(spearman_exact_pvals(np.array([np.nan, 1.0]), 5)[0])
    assert np.isnan(_spearman_pvals(np.array([np.nan]), 20)[0])
    # r = 1 on 10 samples: 2 of the 10! rank orders, not 0
    assert _spearman_pvals(np.array([1.0]), 10)[0] >= 2 / factorial(10) * (1 - 1e-9)
    # never below the t, which runs anti-conservative in the tails
    p, t_p = _spearman_pvals(np.array([0.7576]), 10)[0], 2 * stdtr(8, -0.7576 * np.sqrt(8 / (1 - 0.7576 ** 2)))
    assert p >= t_p
    # the series counts the observed rank order into the tail: at n = 10 the exact null gives 0.0490 for r = 1 - 6 * 58 / 990
    assert 0.0485 < _spearman_pvals(np.array([1 - 6 * 58 / 990]), 10)[0] < 0.0500


def test_detection_test_is_exact():
    from math import comb
    from glycowork.glycan_data.stats import _fisher_2xk
    assert np.isclose(_fisher_2xk(((0, 3), (3, 3))), 0.1)
    # far below the 1e-4 a Monte Carlo test of 9999 resamples can report
    assert _fisher_2xk(tuple(sorted(((20, 23), (0, 24), (12, 22), (10, 21))))) < 1e-8
    # a table too wide to walk falls back to a seeded Monte Carlo test, here at its floor of 1 / 10,000
    assert np.isclose(_fisher_2xk(tuple(sorted((x, 40) for x in [3, 7, 12, 18, 20, 22, 25, 28, 30, 33, 35, 38]))), 1e-4)
    # equal to brute force
    groups = [list(range(0, 3)), list(range(3, 6)), list(range(6, 10))]
    row = np.array([1, 1, 0, 0, 0, 0, 1, 1, 1, 1], dtype = bool)
    p, v = detection_test(row[None], groups)
    sizes, counts, m = [3, 3, 4], [2, 0, 4], 6
    weight = lambda xs: comb(3, xs[0]) * comb(3, xs[1]) * comb(4, xs[2])
    tables = [(a, b, m - a - b) for a in range(4) for b in range(4) if 0 <= m - a - b <= 4]
    assert np.isclose(p[0], sum(weight(x) for x in tables if weight(x) <= weight(counts)) / comb(10, m))
    assert 0 < v[0] <= 1
    # no margin to test on gives p = 1 instead of an exception
    assert detection_test(np.zeros((1, 10), dtype = bool), groups)[0][0] == 1.0
    # paired: McNemar on the discordant pairs
    paired = np.array([1, 1, 1, 0, 0, 0], dtype = bool)
    assert np.isclose(detection_test(paired[None], [[0, 1, 2], [3, 4, 5]], paired = True)[0][0], 0.25)
    # the censored interaction test: without non-detections the F test of the interaction; a glycan lost in one of four cells of three samples, well above the detection limit
    # elsewhere, is held to the detection test within its group and level (3 of 3 against 0 of 3, p = 0.1), as a glycan lost in a group of three is
    from glycowork.glycan_data.stats import censored_interaction_test
    rng = np.random.default_rng(0)
    a, b = np.repeat([0, 1], 6), np.tile(np.repeat([0, 1], 3), 2)
    Y = rng.normal(size = (3, 12)) + a
    p, F, h = censored_interaction_test(Y, np.ones((3, 12), bool), np.full((3, 12), -np.inf), a, b)
    D_add, D_full = np.column_stack([np.ones(12), a, b]).astype(float), ((a * 2 + b)[:, None] == np.arange(4)).astype(float)
    for i in range(3):
        ssr_add, ssr_full = [np.linalg.lstsq(D, Y[i], rcond = None)[1][0] for D in (D_add, D_full)]
        assert np.isclose(F[i], (ssr_add - ssr_full) / (ssr_full / 8))
    assert np.allclose(h, 0)
    y = np.array([3.5, 3.8, 3.3, 3.6, 3.2, 3.9, 3.4, 3.7, 3.1, -9, -9, -9])
    p, F, h = censored_interaction_test(y[None], (y > 0)[None], np.zeros((1, 12)), a, b)
    assert np.isclose(p[0], 0.1) and np.isclose(h[0], -np.pi)
    # hundreds of samples per cell: the exact test of the strata taken together gives way to Bonferroni over each stratum's own
    a, b = np.tile(np.repeat([0, 1, 2], 150), 2), np.repeat([0, 1], 450)
    rng = np.random.default_rng(0)
    seen = rng.random(900) < np.where((a == 2) & (b == 1), 0.2, 0.8)
    p, F, h = censored_interaction_test(np.where(seen, rng.normal(3, 1, 900), -9)[None], seen[None], np.zeros((1, 900)), a, b)
    assert p[0] < 1e-20 and F[0] > 50 and h[0] < -1


def test_get_BF_small_p():
    from scipy.special import ndtri
    assert np.isfinite(get_BF(20, 1e-17))
    assert get_BF(20, 1e-17) > get_BF(20, 1e-15) > get_BF(20, 1e-10)
    assert np.isclose(np.log(get_BF(20, 1e-15, z = True)), 0.5 * ndtri(5e-16) ** 2 + 0.5 * np.log(max(2 / 20, 1 / np.sqrt(20))))


def test_studentized_range_isf():
    from glycowork.glycan_data.stats import _studentized_range_isf, _studentized_range_sf
    for alpha, k, df in [(0.05, 3, 6), (0.01, 2, 2), (0.05, 16, 1000), (0.1, 2, 1)]:
        assert np.isclose(_studentized_range_sf(np.array([_studentized_range_isf(alpha, k, df)]), k, df)[0], alpha, rtol = 1e-9)
    assert np.isclose(_studentized_range_isf(0.05, 3, 6), 4.339195477, atol = 1e-8)  # tables: 4.34


def test_estimate_technical_variance():
    # Create test data
    data = pd.DataFrame({
        'sample1': [1, 2, 3],
        'sample2': [4, 5, 6],
        'sample3': [7, 8, 9]
    })
    group1 = ['sample1', 'sample2']
    group2 = ['sample3']
    # Test variance estimation
    # Monte Carlo DE is only reproducible if the seed reaches the sampler
    a = estimate_technical_variance(data, group1, group2, num_instances = 4, random_state = 42)
    b = estimate_technical_variance(data, group1, group2, num_instances = 4, random_state = 42)
    assert np.allclose(a.values, b.values)
    result = estimate_technical_variance(data, group1, group2, num_instances = 10)
    assert result.shape[1] == (len(group1) + len(group2)) * 10
    # a reference leaves a floored feature out of each geometric mean, and the floor keeps every draw finite
    sim = estimate_technical_variance(pd.DataFrame({'a': [10., 20., 1e-9], 'b': [12., 18., 1e-9]}), ['a'], ['b'], num_instances = 4, random_state = 0, reference = [0, 1])
    assert np.isfinite(sim.values).all() and np.allclose(sim.iloc[:2].mean(axis = 0), 0, atol = 0.5)


def test_missforest():
    # Test MissForest imputation
    data = pd.DataFrame({
        'A': [1, np.nan, 3, 4],
        'B': [np.nan, 2, 3, 4],
        'C': [1, 2, np.nan, 4]
    })
    mf = MissForest()
    imputed = mf.fit_transform(data)
    assert not imputed.isnull().any().any()
    assert imputed.shape == data.shape
    with pytest.raises(ValueError):  # circadian imputation needs to know the time of each column
        MissForest(circadian = True).fit_transform(data)
    # Enough features for the intensity-dependent (MNAR) missingness model, with timepoints as a count or as explicit times
    rng = np.random.default_rng(0)
    wide = pd.DataFrame(np.exp2(rng.normal(3, 1, (8, 6))), columns = [f's{i}' for i in range(6)])
    wide.iloc[0, [1, 3]] = wide.iloc[4, 2] = np.nan
    for mf in (MissForest(random_state = 0, max_iter = 2),
               MissForest(circadian = True, timepoints = 3, replicates = 2, periods = [2], random_state = 0, max_iter = 2),
               MissForest(circadian = True, timepoints = [0, 1, 2, 0, 1, 2], periods = [3], random_state = 0, tol = 1e3)):
        imputed = mf.fit_transform(wide)
        assert not imputed.isnull().any().any() and imputed.shape == wide.shape


def test_impute_biosynthetic_draw():
    rng = np.random.default_rng(0)
    data = pd.DataFrame(np.exp2(rng.normal(3, 1, (8, 24))), columns = [f's{i}' for i in range(24)])
    data.iloc[1, [2, 7, 15]] = data.iloc[5, [0, 11]] = np.nan
    missing = data.isna().to_numpy()
    drawn = impute_biosynthetic(data, draw = True)
    assert np.allclose(drawn.to_numpy()[~missing], data.to_numpy()[~missing])  # measured values pass through untouched
    assert drawn.equals(impute_biosynthetic(data, draw = True))  # reproducible without a random_state
    assert not np.allclose(drawn.to_numpy()[missing], impute_biosynthetic(data).to_numpy()[missing])  # imputed values scatter around the conditional mean
    df = data.fillna(0)
    df.insert(0, 'glycan', [f'g{i}' for i in range(8)])
    out = impute_and_normalize(df, [df.columns[1:].tolist()], circadian = True)
    assert out.iloc[:, 1:].notna().all().all() and (out.iloc[:, 1:] > 0).all().all()


def test_impute_biosynthetic():
    rng = np.random.default_rng(0)
    glycans = ['Gal(b1-4)GlcNAc', 'Fuc(a1-2)Gal(b1-4)GlcNAc', 'Neu5Ac(a2-3)Gal(b1-4)GlcNAc', 'Neu5Ac(a2-6)Gal(b1-4)GlcNAc',
               'Gal(b1-3)GlcNAc', 'Fuc(a1-2)Gal(b1-3)GlcNAc', 'GlcNAc(b1-3)Gal(b1-4)GlcNAc', 'Gal(b1-4)GlcNAc(b1-3)Gal(b1-4)GlcNAc']
    data = pd.DataFrame(np.exp2(rng.normal(3, 1, (8, 6))), columns = [f's{i}' for i in range(6)])
    data.iloc[1, 2] = data.iloc[4, 0] = data.iloc[6, 5] = np.nan
    imputed = impute_biosynthetic(data, glycans = glycans)
    assert imputed.shape == data.shape and imputed.notna().all().all() and (imputed > 0).all().all()
    observed = data.notna().to_numpy()
    assert np.allclose(imputed.to_numpy()[observed], data.to_numpy()[observed])  # measured values pass through untouched
    assert imputed.equals(impute_biosynthetic(data, glycans = glycans))  # reproducible without a random_state
    assert impute_biosynthetic(data, glycans = ['H3N4', 'H4N4', 'H5N4', 'H5N4F1', 'H5N4A1', 'H5N4A2', 'H5N4F1A2', 'H6N5']).notna().all().all()
    assert impute_biosynthetic(data, glycans = [f'P12345_N{i}' for i in range(8)]).notna().all().all()  # labels that are not glycans fall back to no loadings
    assert impute_biosynthetic(data).notna().all().all()
    assert impute_biosynthetic(data.fillna(1)).equals(data.fillna(1))  # nothing to impute
    # cells never measured are not non-detections, so the censoring step leaves them alone, also next to real non-detections
    import glycowork.glycan_data.stats as stats_module
    X = 2 ** np.random.default_rng(1).normal(3, 1, (30, 12))
    X[X < np.quantile(X, 0.15)] = np.nan
    unmeasured = np.zeros(X.shape, bool)
    unmeasured[:6, :3] = True
    X[unmeasured] = np.nan
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(stats_module, '_censored_mean', lambda mu, *args: np.full(np.shape(mu), -50.0))
        out = np.log2(impute_biosynthetic(pd.DataFrame(X), unmeasured = unmeasured, random_state = 0).to_numpy(dtype = float))
    assert (out[unmeasured] > -40).all() and np.isclose((out - np.log2(np.nansum(X, axis = 0) / 100))[np.isnan(X) & ~unmeasured], -50).any()  # each sample is fitted as percent of its measured total
    # a sample with more material loaded is imputed in its own units and leaves the imputations of the others alone
    loaded = data.copy()
    loaded['s0'] *= 7
    out = impute_biosynthetic(loaded, glycans = glycans)
    out['s0'] /= 7
    assert np.allclose(out, imputed, rtol = 1e-9)
    # the cross-validation folds stop early, as they only choose the model: fitted to convergence, they choose the same one, with the same imputations
    fit, censored = stats_module._factor_fit, impute_biosynthetic(pd.DataFrame(X), unmeasured = unmeasured)
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(stats_module, '_factor_fit', lambda *args, tol = 1e-6, **kwargs: fit(*args, **kwargs))
        assert impute_biosynthetic(data, glycans = glycans).equals(imputed) and impute_biosynthetic(pd.DataFrame(X), unmeasured = unmeasured).equals(censored)


def test_impute_biosynthetic_edge_cases():
    rng = np.random.default_rng(0)
    data = pd.DataFrame(np.array([0.5, 2.0, 10.0, 30.0, 50.0])[:, None] * np.exp2(rng.normal(0, 0.1, (5, 20))))
    data.iloc[0, :12] = np.nan  # the faintest glycan sits below the detection limit in most samples
    data.iloc[1, :3] = np.nan
    with warnings.catch_warnings():
        warnings.simplefilter('error')  # far above the detection limit the censoring correction was a 0/0 ratio
        assert impute_biosynthetic(data).notna().all().all()
        assert impute_biosynthetic(data.iloc[:1]).notna().all().all()  # a single glycan
        assert impute_biosynthetic(
            data.iloc[:, :1]).notna().all().all()  # a single sample: no cell can be held out for cross-validation
    # a glycan never detected used to get the default level 0 (about 1% of the sample); its non-detections now place it below every measured value
    never = pd.concat([data, pd.DataFrame(np.nan, index = [5], columns = data.columns)])
    assert (impute_biosynthetic(never).iloc[5] < never.min()).all()
    # cells that were never measured carry no censoring information: with all missing cells unmeasured, nothing is read as a non-detection
    assert impute_biosynthetic(data, unmeasured = data.isna().to_numpy()).equals(impute_biosynthetic(data, mnar = False))
    empty = pd.DataFrame(np.zeros((5, 3)))
    with pytest.warns(UserWarning, match = "no observed value"):
        assert impute_biosynthetic(empty).equals(empty)


def test_impute_biosynthetic_stable():
    # A 1e-12 change of one sample moved imputations by up to 5e-4 log2 (0.03 inside get_differential_expression): on human_retina_GSL_PMC5173345 the censored levels stopped
    # near a hard detection limit at each sample's lowest measured value, and on human_colorectal_N_PMID26085185, rounded to 0.1 %, equally stable partners were ordered by rounding
    for name in ['human_retina_GSL_PMC5173345', 'human_colorectal_N_PMID26085185']:
        df = getattr(glycomics_data_loader, name)
        samples = list(df.group1) + list(df.group2)
        data = df[samples].astype(float).replace(0, np.nan)
        keep = data.notna().any(axis = 1).to_numpy()
        data, glycans = data[keep], df.iloc[:, 0][keep].tolist()
        base = np.log2(impute_biosynthetic(data, glycans = glycans).to_numpy())
        for col in samples[:4]:
            nudged = data.copy()
            nudged[col] *= 1 + 1e-12
            assert np.abs(np.log2(impute_biosynthetic(nudged, glycans = glycans).to_numpy()) - base).max() < 1e-8


def test_impute_biosynthetic_order():
    # Held-out cells, partner ties, and drawn noise were taken by position, so listing the same samples or glycans in another order changed the imputations
    df = glycomics_data_loader.human_gastric_O_PMC5762837  # lists two glycans twice
    samples = list(df.group1) + list(df.group2)
    data = df[samples].astype(float).replace(0, np.nan)
    keep = data.notna().any(axis = 1).to_numpy()
    data, glycans = data[keep].reset_index(drop = True), df.iloc[:, 0][keep].tolist()
    rows, cols = np.random.default_rng(0).permutation(len(data)), np.random.default_rng(1).permutation(len(samples))
    unmeasured = np.zeros(data.shape, bool)
    unmeasured[:20, :2] = data.iloc[:20, :2].isna()
    for kwargs in ({}, {'draw': True}, {'unmeasured': unmeasured}):
        shuffled = {**kwargs, 'unmeasured': unmeasured[np.ix_(rows, cols)]} if 'unmeasured' in kwargs else kwargs
        out = impute_biosynthetic(data.iloc[rows, cols], glycans = [glycans[i] for i in rows], **shuffled)
        assert out.loc[data.index, data.columns].equals(impute_biosynthetic(data, glycans = glycans, **kwargs))
    # so a trend test no longer depends on the order of the sample columns
    df = glycomics_data_loader.human_colorectal_butyrate_O_PMID36669592
    by_group = pd.DataFrame(df)[[df.columns[0]] + list(df.group1) + list(df.group2)]
    a, b = [get_time_series(x, formula = '~ day * group', metadata = df.metadata).set_index('Glycan')['p-val'] for x in (pd.DataFrame(df), by_group)]
    assert np.allclose(a, b.loc[a.index], rtol = 1e-9)
    # nor does a comparison depend on which group comes first, or on the order of the glycans: 9 of these 100 are N-glycans, and one of them in the first row switched CLR to ALR
    df = glycomics_data_loader.mouse_gastric_O_PMID40667878
    data, group1, group2 = pd.DataFrame(df), list(df.group1), list(df.group2)
    n_first = data.iloc[np.argsort([not enforce_class(g, 'N') for g in data.iloc[:, 0]], kind = 'stable')].reset_index(drop = True)
    a, b, c = [get_differential_expression(x, g1, g2) for x, g1, g2 in ((data, group1, group2), (data, group2, group1), (n_first, group1, group2))]
    assert a.attrs['transform'] == c.attrs['transform'] == 'CLR'
    a, b, c = [x.set_index('Glycan')['p-val'] for x in (a, b, c)]
    assert np.allclose(a, b.loc[a.index], rtol = 1e-6) and np.allclose(a, c.loc[a.index], rtol = 1e-6)


def test_factor_fit_converges():
    # 30 rounds of alternating least squares stopped short of the optimum (0.064 log2 here, up to 2.3 on shipped tables), since shifting the glycan intercepts against
    # the sample activities changes no fitted value; at rank 0 the fit is a ridge regression, whose solution it now reaches, and with free factors a tighter tolerance no longer moves it
    from glycowork.glycan_data.stats import _factor_fit
    rng = np.random.default_rng(0)
    n, m, k = 40, 8, 4
    F = rng.poisson(2, (n, k)).astype(float)
    F -= F.mean(axis = 0)
    L = rng.normal(0, 1, n)[:, None] + F @ rng.normal(0, 0.5, (k, m)) + rng.normal(0, 0.3, (n, m))
    W = (rng.random((n, m)) > 0.3).astype(float)
    prior = (rng.normal(-1, 1, n), np.where(rng.random(n) < 0.5, 2.0, 0.0))
    # least squares on the used cells (glycan intercept, sample intercept, step activities), with the ridges and the prior as extra rows
    i, j = np.nonzero(W)
    X = np.zeros((len(i) + n + m + m * k, n + m + m * k))
    X[np.arange(len(i)), i] = X[np.arange(len(i)), n + j] = 1
    X[np.arange(len(i))[:, None], n + m + j[:, None] * k + np.arange(k)] = F[i]
    X[len(i) + np.arange(n + m + m * k), np.arange(n + m + m * k)] = np.sqrt(np.r_[1e-6 + prior[1], np.full(m, 1e-6), np.ones(m * k)])
    theta = np.linalg.lstsq(X, np.r_[L[i, j], prior[1] * prior[0] / np.sqrt(1e-6 + prior[1]), np.zeros(m + m * k)], rcond = None)[0]
    exact = theta[:n, None] + theta[n:n + m] + F @ theta[n + m:].reshape(m, k).T
    assert np.abs(_factor_fit(L, W, F, 0, 1.0, prior = prior) - exact).max() < 1e-5
    for rank in (1, 2):
        assert np.abs(_factor_fit(L, W, F, rank, 1.0, prior = prior) - _factor_fit(L, W, F, rank, 1.0, tol = 1e-10, prior = prior)).max() < 1e-4


def test_impute_and_normalize():
    # Test imputation and normalization
    data = pd.DataFrame({
        'glycan': ['Gal', 'GlcNAc', 'Man'],
        'sample1': [1, 0, 3],
        'sample2': [0, 2, 0],
        'sample3': [3, 0, 3]
    })
    groups = [['sample1', 'sample2'], ['sample3']]
    result = impute_and_normalize(data, groups)
    assert result.shape == data.shape
    assert not (result.iloc[:, 1:] == 0).any().any()
    assert abs(result.iloc[:, 1:].sum().sum() - 300) < 1e-5  # Check normalization to 100%
    data.columns = [0] + data.columns.tolist()[1:]
    result = impute_and_normalize(data, groups)
    with pytest.raises(ValueError):  # min_samples is a fraction, not a percentage
        impute_and_normalize(data, groups, min_samples = 10)


def test_variance_based_filtering():
    # Test variance-based filtering
    data = pd.DataFrame({
        'A': [1, 2, 3],
        'B': [1.1, 1.9, 3.1],
        'C': [2, 2, 2]  # Low variance
    }).T
    filtered, discarded = variance_based_filtering(data, min_feature_variance=0.1)
    assert len(filtered) + len(discarded) == len(data)
    assert len(discarded) == 1  # The constant feature should be discarded


def test_get_glycoform_diff():
    # Test glycoform differential expression
    result_df = pd.DataFrame({
        'Glycosite': ['Prot1_123_H5N4', 'Prot1_123_H6N5', 'Prot2_456_H4N3'],
        'p-val': [0.005, 0.01, 0.02],
        'corr p-val': [0.01, 0.02, 0.03],
        'Effect size': [0.5, 0.6, 0.7]
    })
    result = get_glycoform_diff(result_df, alpha=0.05, level='peptide')
    assert 'Glycosite' in result.columns
    assert 'corr p-val' in result.columns
    assert 'significant' in result.columns
    assert 'Effect size' in result.columns
    result = get_glycoform_diff(result_df, alpha = 0.05, level = 'protein')
    # Aggregating to glycosites must not drop the contrasts, name, provenance, and alpha the caller carried
    tagged = GlycoDataFrame(result_df, name = 'demo', paired = True, provenance = {'doi': 'x'})
    tagged.attrs['alpha'] = 0.03
    out = get_glycoform_diff(tagged, alpha = 0.03, level = 'peptide')
    assert out.name == 'demo' and out.paired and out.provenance == {'doi': 'x'} and out.attrs['alpha'] == 0.03
    # Accessions and motif names can hold underscores; the site is the last all-numeric field
    entry = pd.DataFrame({'Glycan': ['IGHG1_HUMAN_180_H5N4', 'IGHG1_HUMAN_180_Terminal_LacNAc_type2', 'IGHG1_MOUSE_176_H5N4', 'IGHG1_MOUSE_201_H5N4'],
                          'p-val': [0.01, 0.02, 0.03, 0.04], 'Effect size': [1.0, 2.0, 3.0, 4.0]})
    assert sorted(get_glycoform_diff(entry, level = 'peptide')['Glycosite']) == ['IGHG1_HUMAN_180', 'IGHG1_MOUSE_176', 'IGHG1_MOUSE_201']
    assert sorted(get_glycoform_diff(entry, level = 'protein')['Glycosite']) == ['IGHG1_HUMAN', 'IGHG1_MOUSE']


def test_split_glycoform_id():
    assert split_glycoform_id('P02763_33_H5N2') == ('P02763_33', 'H5N2')
    assert split_glycoform_id('P02763_31+40_H10N8') == ('P02763_31+40', 'H10N8')
    assert split_glycoform_id('O43866_226/229_H4N5') == ('O43866_226/229', 'H4N5')
    assert split_glycoform_id('A1AG1_HUMAN_93_Neu5Ac(a2-3)Gal(b1-4)GlcNAc') == ('A1AG1_HUMAN_93', 'Neu5Ac(a2-3)Gal(b1-4)GlcNAc')
    assert split_glycoform_id('P01857_180_Terminal_LacNAc_type2') == ('P01857_180', 'Terminal_LacNAc_type2')
    assert split_glycoform_id('P1_N93_H5N4') == ('P1_N93', 'H5N4')  # without a numeric site, the last underscore splits as before
    assert split_glycoform_id('Gal(b1-4)Glc') == ('', 'Gal(b1-4)Glc')


def test_replace_outliers_winsorization():
    # Test Winsorization-based outlier replacement
    data = pd.Series([1, 2, 3, 10, 2, 3, 1, 2, 3, 1])  # 10 is an outlier
    data = data.to_frame().T
    result = replace_outliers_winsorization(data).iloc[0]
    assert max(result) < 10  # Outlier should be replaced
    assert len(result) == 10
    result = replace_outliers_winsorization(data, cap_side='lower')
    result = replace_outliers_winsorization(data, cap_side='upper')
    assert replace_outliers_winsorization(pd.DataFrame([[0] + list(range(1, 45))])).iloc[0, 0] == 0  # a zero is a missing value for the imputer, not a low outlier to cap
    try:
        result = replace_outliers_winsorization(data, cap_side='wrong')
        return False
    except:
        pass


def test_replace_outliers_winsorization_relative():
    # With relative = True a value is capped by its share of its sample, so a sample that only had more material loaded is not clipped on every glycan
    data = pd.DataFrame({'glycan': list('abcdef'), **{f's{i}': [10., 20., 30., 40., 50., 60.] for i in range(1, 6)}})
    data['s6'] = [x * 7 for x in data['s1']]
    assert replace_outliers_winsorization(data)['s6'].tolist() != data['s6'].tolist()  # on raw values, every glycan of the loaded sample is an outlier
    assert replace_outliers_winsorization(data, relative = True)['s6'].tolist() == data['s6'].tolist()
    data.loc[0, 's6'] = 2000.  # a value that is extreme within its sample is still capped
    assert replace_outliers_winsorization(data, relative = True).loc[0, 's6'] < 2000
    # a row mask takes the totals from those rows only, so a row outside it does not move the shares of the others
    extra = pd.concat([data, pd.DataFrame({'glycan': ['g'], **{f's{i}': [i * 100.] for i in range(1, 7)}})], ignore_index = True)
    mask = np.arange(len(extra)) < len(data)
    assert replace_outliers_winsorization(extra, relative = mask).iloc[:len(data)].equals(replace_outliers_winsorization(data, relative = True))


def test_differential_expression_invariant_to_sample_loading():
    # Abundances are normalized to percent per sample, so scaling one sample's raw values must not change any result, also with imputed non-detections
    # and with a glycan absent from a whole group, whose floor is a share of each sample (added in raw units, it moved these results by up to 0.21)
    df = sample_comp_glycomics_data()
    group1 = [k for k in df.columns if 'control' in k]
    group2 = [k for k in df.columns if 'tumor' in k]
    gaps = df.copy()
    gaps.loc[0, ['control_2', 'tumor_4']] = 0
    gaps.loc[4, group1] = 0
    for data, impute in ((df, False), (gaps, False), (gaps, True)):
        loaded = data.copy()
        loaded['control_1'] *= 7
        res = get_differential_expression(data, group1 = group1, group2 = group2, impute = impute).set_index('Glycan').sort_index()
        res_loaded = get_differential_expression(loaded, group1 = group1, group2 = group2, impute = impute).set_index('Glycan').sort_index()
        assert np.allclose(res[['Log2FC', 'p-val', 'Effect size']], res_loaded[['Log2FC', 'p-val', 'Effect size']])

def test_perform_tests_monte_carlo():
    # Test Monte Carlo testing
    group_a = pd.DataFrame(np.random.normal(0, 1, (5, 100)))
    group_b = pd.DataFrame(np.random.normal(0.5, 1, (5, 100)))
    raw_p, adj_p, effect = perform_tests_monte_carlo(
        group_a, group_b, num_instances=10
    )
    assert len(raw_p) == len(adj_p) == len(effect) == 5
    assert all(0 <= p <= 1 for p in raw_p)
    assert all(0 <= p <= 1 for p in adj_p)
    # the within-instance correction is calibrated to alpha, so a looser alpha cannot yield larger adjusted p-values
    loose = perform_tests_monte_carlo(group_a, group_b, num_instances = 10, alpha = 0.2)[1]
    assert all(l <= a + 1e-12 for l, a in zip(loose, adj_p))
    # a fixed p-value (a detection test) replaces the test in every instance
    assert perform_tests_monte_carlo(group_a, group_b, num_instances = 10, fixed_pvals = np.array([np.nan, 0.5, np.nan, np.nan, np.nan]))[0][1] == 0.5


def test_spearman_exact_pvals():
    # 2 of the 120 rank orders of 5 samples reach |r| = 1 and 10 reach |r| >= 0.9; spearmanr's t approximation calls r = 1 p < 1e-20
    assert np.allclose(spearman_exact_pvals(np.array([1.0, -1.0, 0.9, 0.0]), 5), [2 / 120, 2 / 120, 10 / 120, 1.0])
    rng = np.random.default_rng(0)
    r = np.array([np.corrcoef(rng.permutation(6), np.arange(6))[0, 1] for _ in range(4000)])  # without ties, a Spearman r under the null is the correlation of a random rank order with the identity
    assert (spearman_exact_pvals(r, 6) < 0.05).mean() <= 0.055  # calibrated under the null
    assert isinstance(spearman_exact_pvals(0.5, 5), float)


def test_hsic():
    rng = np.random.default_rng(0)
    x = rng.normal(size=200)
    assert hsic(x, rng.normal(size=200))[1] > 0.05  # independent: non-significant
    assert hsic(x, x**2 + rng.normal(size=200, scale=0.1))[1] < 0.05  # nonlinear dependence: significant
    assert hsic([0, 0, 1, 1], [0, 1, 0, 1])[1] == 1.0  # rounding put the statistic below 0, which gave NaN


def test_structure_cache():
    from glycowork.motif.annotate import _cached_annotation, _motif_occurrences
    df = glycomics_data_loader.human_ovarian_O_PMC4468167
    groups = {'group1': list(df.group1), 'group2': list(df.group2)}
    _cached_annotation.cache_clear()
    _motif_occurrences.cache_clear()
    cold = get_differential_expression(df, motifs = True, feature_set = ['exhaustive', 'known'], **groups)
    warm = get_differential_expression(df, motifs = True, feature_set = ['exhaustive', 'known'], **groups)
    pd.testing.assert_frame_equal(pd.DataFrame(cold), pd.DataFrame(warm))
    assert _cached_annotation.cache_info().hits and _motif_occurrences.cache_info().hits
    glycans = df.iloc[:, 0].tolist()
    # what a caller does to the returned counts stays with that caller, and other feature sets get their own annotation
    _, counts = quantify_motifs(pd.DataFrame(df.iloc[:, 1:]), glycans = glycans, feature_set = ['known'], return_counts = True)
    counts.iloc[:, 0] = -1
    assert (quantify_motifs(pd.DataFrame(df.iloc[:, 1:]), glycans = glycans, feature_set = ['known'], return_counts = True)[1] >= 0).all().all()
    assert quantify_motifs(pd.DataFrame(df.iloc[:, 1:]), glycans = glycans, feature_set = ['exhaustive'], return_counts = True)[1].columns.tolist() != counts.columns.tolist()


def test_no_fresh_draws(sample_time_series_data, sample_jtk_df, sample_glycoshift_df):
    from scipy.stats import linregress
    from glycowork.motif.analysis import get_glycan_change_over_time
    df1, df2 = sample_comp_glycomics_data(), sample_comp_glycomics_data_corr()
    group1, group2 = ['sample1', 'sample2'], ['sample3', 'sample4']
    # the same call twice gives the same result, whatever the shared generator did in between
    for run in [lambda: get_time_series(sample_time_series_data, impute = False), lambda: get_time_series(sample_time_series_data, impute = False, motifs = True),
                lambda: get_jtk(sample_jtk_df, timepoints = 8, interval = 3), lambda: get_cosinor(sample_jtk_df, timepoints = 8, interval = 3),
                lambda: get_SparCC(df1, df2)[0], lambda: get_glycoshift_per_site(sample_glycoshift_df, group1 = group1, group2 = group2)]:
        pd.testing.assert_frame_equal(run(), run())
    # scale uncertainty only widens a test, and without it the tests are the plain ones
    x = np.column_stack([np.arange(8.0), 0.1 * np.arange(8.0) + np.array([0.1, -0.2, 0.05, 0.1, -0.1, 0.2, -0.05, -0.1])])
    assert get_glycan_change_over_time(x)[1] == linregress(x[:, 0], x[:, 1]).pvalue
    assert get_glycan_change_over_time(x)[1] < get_glycan_change_over_time(x, scale_var = 0.07 ** 2)[1]
    assert get_glycan_change_over_time(x, degree = 2)[1] < get_glycan_change_over_time(x, degree = 2, scale_var = 0.07 ** 2)[1]
    t = np.repeat(np.arange(0, 24, 3.0), 3)
    y = np.cos(2 * np.pi * t / 24) + np.random.default_rng(0).normal(scale = 0.2, size = len(t))
    assert cosinor_fit(y, t)['p_value'] < cosinor_fit(y, t, scale_var = 0.07 ** 2)['p_value']
    y = np.cos(2 * np.pi * np.arange(0, 24, 3.0) / 24) + np.random.default_rng(0).normal(scale = 0.2, size = 8)
    assert cosinor_fit(y, np.arange(0, 24, 3.0))['p_value'] < cosinor_fit(y, np.arange(0, 24, 3.0), scale_var = 0.07 ** 2)['p_value']


def test_cosinor_fit():
    t = np.repeat(np.arange(0, 48, 6.0), 3)
    rng = np.random.default_rng(0)
    for peak in (3, 6, 9, 21):
        res = cosinor_fit(2 + 0.8 * np.cos(2 * np.pi * (t - peak) / 24) + rng.normal(scale = 0.05, size = len(t)), t)
        assert abs(res['acrophase'] - peak) < 0.5  # the peak time, not its mirror image 24 - peak
        assert abs(res['amplitude'] - 0.8) < 0.1 and abs(res['mesor'] - 2) < 0.1
        assert res['p_value'] < 1e-4 and res['r_squared'] > 0.95 and len(res['y_hat']) == 8
    assert cosinor_fit(rng.normal(size = len(t)), t)['p_value'] > 0.05  # no rhythm
    flat = cosinor_fit(np.full(len(t), 3.0), t)
    assert flat['p_value'] == 1.0 and flat['amplitude'] < 1e-6
    with warnings.catch_warnings():
        warnings.simplefilter(
            'error')  # without replicates there are no standard errors: an unweighted fit, not a degrees-of-freedom warning
        res = cosinor_fit(np.cos(2 * np.pi * np.arange(0, 24, 2) / 12), np.arange(0, 24, 2.0), period = 12)
    assert res['p_value'] < 1e-6 and min(res['acrophase'], 12 - res['acrophase']) < 1e-6


def test_pvca():
    rng = np.random.default_rng(0)
    batch, group = np.tile([0, 1, 2], 10), np.repeat([0, 1], 15)
    data = rng.normal(size = (40, 30)) + 2 * np.outer(rng.normal(size = 40), group) + np.outer(rng.normal(size = 40),
                                                                                               batch == 1)  # features x samples
    res = pvca(data, {'batch': batch, 'group': group})
    assert list(res) == ['batch', 'group', 'residual'] and abs(sum(res.values()) - 100) < 1e-8
    assert res['group'] > res['batch'] > 5
    assert pvca(pd.DataFrame(data), {'batch': list(batch), 'group': list(group)}) == pytest.approx(res)
    signal = rng.normal(size = (40, 30)) + 3 * np.outer(rng.normal(size = 40), group)
    confounded = np.array([0] * 12 + [1] * 3 + [0] * 3 + [1] * 12)
    res = pvca(signal, {'batch': confounded, 'group': group})
    assert res['batch'] < 5 < res['group']  # batch labels that track the groups claim none of the group variance
    assert pvca(signal, {'group': group})['group'] > 30
    assert pvca(np.zeros((5, 6)), {'group': [0, 0, 0, 1, 1, 1]}) == {'group': 0.0, 'residual': 0.0}
    rank_one = np.outer(rng.normal(size = 40), group) + 1.0  # one component carries all variance, every other one is numerically empty
    assert pvca(rank_one, {'group': group})['group'] == pytest.approx(100)


def test_glycan_to_graph():
    glycan = "Gal(b1-4)GlcNAc"
    node_dict, adj_matrix = glycan_to_graph(glycan)
    assert len(node_dict) == 3 # Gal, b1-4, GlcNAc
    assert adj_matrix.shape == (3, 3)
    assert adj_matrix[0, 1] == 1  # Gal connected to linkage
    assert adj_matrix[1, 2] == 1  # Linkage connected to GlcNAc


def test_glycan_to_nxGraph():
    glycan = "Gal(b1-4)GlcNAc"
    graph = glycan_to_nxGraph(glycan)
    assert len(graph.nodes) == 3
    assert len(graph.edges) == 2
    assert all('string_labels' in data for _, data in graph.nodes(data = True))
    assert len(glycan_to_nxGraph('')) == 0
    # A glycoletter outside libr gets the index the models reserve for unknown tokens, instead of raising a KeyError
    assert [d['labels'] for _, d in glycan_to_nxGraph('Gal(b1-4)GlcNAc', libr = {'Gal': 0, 'GlcNAc': 1}).nodes(data = True)] == [0, 2, 1]


def test_compare_glycans():
    # Test identical glycans
    assert compare_glycans("Gal(b1-4)GlcNAc", "Gal(b1-4)GlcNAc")
    # Test order-specificity of comparison
    assert not compare_glycans("Gal(b1-4)GlcNAc", "GlcNAc(b1-4)Gal")
    # Test non-equivalent glycans
    assert not compare_glycans("Gal(b1-4)GlcNAc", "Man(a1-3)GlcNAc")
    with pytest.raises(ValueError, match = 'not a valid linkage'):  # a malformed linkage with alternative positions, instead of 'substring not found'
        compare_glycans("Neu5Ac(?3/6)Gal", "Neu5Ac(a2-3)Gal")
    # Test with PTM wildcards
    assert compare_glycans("Gal6S(b1-4)GlcNAc", "GalOS(b1-4)GlcNAc")
    assert compare_glycans("Gal6S(b1-3)GalNAc4S", "GalOS(b1-3)GalNAc4/6S")
    assert compare_glycans("Gal6S(b1-4)GlcNAc", "Gal3/6S(b1-4)GlcNAc")
    res, mappy = compare_glycans('Fuc(a1-2)Gal(b1-4)GlcNAc6S(b1-6)[Neu5Ac(a2-3)Gal(b1-3)]GalNAc', graph_to_string(glycan_to_nxGraph('Fuc(a1-2)Gal(b1-4)GlcNAc6S(b1-6)[Neu5Ac(a2-3)Gal(b1-3)]GalNAc'), order_by='linkage'), return_matches=True)
    # Test narrow monosaccharide wildcards
    assert compare_glycans("GlcNAc/GalNAc(?1-3/4)Gal(b1-3)GalNAc", "GlcNAc(a1-4)Gal(b1-3)GalNAc")
    assert compare_glycans('{6S}Gal(b1-3)GalNAc', '{OS}Gal(b1-3)GalNAc')
    # Test that 'O' only wildcards unknown PTM positions, so stated positions still have to agree
    assert not compare_glycans("Gal3S(b1-4)GlcNAcOS", "Gal6S(b1-4)GlcNAc6S")
    assert compare_glycans("Gal6S(b1-4)GlcNAcOS", "Gal6S(b1-4)GlcNAc6S")
    # positions are paired modification by modification, also when only one side states all of them
    assert not compare_glycans("Glc(b1-6)Glc3Ac4PGro(a1-4)Gal", "Glc(b1-6)Glc6AcOPGro(a1-4)Gal")
    assert not subgraph_isomorphism("Gal(b1-4)Glc(b1-6)Glc3Ac4PGro(a1-4)Gal", "Glc6AcOPGro(a1-4)Gal")
    assert compare_glycans("Glc(b1-6)Glc3Ac4PGro(a1-4)Gal", "Glc(b1-6)Glc3AcOPGro(a1-4)Gal")
    assert compare_glycans("GlcOAc6S(a1-4)Gal", "Glc3AcOS(a1-4)Gal")  # Ac at 3 and S at 6 satisfy both
    # Test subsumption (glycan_b is glycan_a or a more specific version of it)
    assert compare_glycans("Gal(b1-3/4)GlcNAc", "Gal(b1-4)GlcNAc", subsumes = True)
    assert not compare_glycans("Gal(b1-4)GlcNAc", "Gal(b1-3/4)GlcNAc", subsumes = True)
    assert not compare_glycans("Gal(b1-3/4)GlcNAc", "Gal(b1-?)GlcNAc", subsumes = True)
    assert compare_glycans("Hex(b1-4)GlcNAc", "Gal(b1-4)GlcNAc", subsumes = True)
    assert compare_glycans("{Fuc(a1-?)}Gal(b1-?)GlcNAc", "Gal(b1-?)[Fuc(a1-?)]GlcNAc", subsumes = True)
    # Test floating parts written in a different order, plain and next to an anchored bit
    assert compare_glycans("{Fuc(a1-2)}{Neu5Ac(a2-3)}Gal(b1-4)GlcNAc", "{Neu5Ac(a2-3)}{Fuc(a1-2)}Gal(b1-4)GlcNAc")
    assert compare_glycans("{Neu5Ac(a2-?)}" + ANCHORED, ANCHORED.replace("}", "}{Neu5Ac(a2-?)}", 1))
    assert compare_glycans(glycan_to_nxGraph("{Neu5Ac(a2-?)}" + ANCHORED), glycan_to_nxGraph("{Neu5Ac(a2-?)}" + ANCHORED))
    assert compare_glycans("GalOS(b1-4)GlcNAc", "Gal6S(b1-4)GlcNAc", subsumes = True)
    assert not compare_glycans("Gal6S(b1-4)GlcNAc", "GalOS(b1-4)GlcNAc", subsumes = True)
    assert compare_glycans("{Fuc(a1-?)}{Fuc(a1-?)}Gal(b1-4)GlcNAc", "Fuc(a1-2)Gal(b1-4)[Fuc(a1-3)]GlcNAc", subsumes = True)
    assert compare_glycans("{Fuc(a1-?)}{Fuc(a1-?)}Gal(b1-4)GlcNAc", "{Fuc(a1-?)}Fuc(a1-2)Gal(b1-4)GlcNAc", subsumes = True)
    assert not compare_glycans("Fuc(a1-2)Gal(b1-4)GlcNAc", "{Fuc(a1-?)}Gal(b1-4)GlcNAc", subsumes = True)
    assert compare_glycans("{6S}Gal(b1-3)GalNAc", "Gal6S(b1-3)GalNAc", subsumes = True)
    lex = "{Gal(b1-4)[Fuc(a1-3)]GlcNAc(b1-2)}Gal(b1-4)GlcNAc(b1-2)Man(a1-3)[Man(a1-6)]Man(b1-4)GlcNAc(b1-4)GlcNAc"
    assert compare_glycans("{Fuc(a1-3)}{Gal(b1-4)GlcNAc(b1-2)}Gal(b1-4)GlcNAc(b1-2)Man(a1-3)[Man(a1-6)]Man(b1-4)GlcNAc(b1-4)GlcNAc", lex, subsumes = True)
    assert compare_glycans("{Gal(b1-4)GlcNAc(b1-2)}{Fuc(a1-3)}Gal(b1-4)GlcNAc(b1-2)Man(a1-3)[Man(a1-6)]Man(b1-4)GlcNAc(b1-4)GlcNAc", lex, subsumes = True)
    assert compare_glycans(glycan_to_nxGraph("Gal3S(b1-4)[Fuc(a1-3)]GlcNAc"), glycan_to_nxGraph("GalOS(b1-4)[Fuc(a1-3)]GlcNAc"))  # an unknown sulfate position matches a known one


def test_subgraph_isomorphism():
    # Test motif presence
    assert subgraph_isomorphism("Gal(b1-4)GlcNAc", "GlcNAc")
    # Test motif count
    assert subgraph_isomorphism("Gal(b1-4)GlcNAc(b1-4)GlcNAc", "GlcNAc", count=True) == 2
    assert subgraph_isomorphism("Man(a1-?)[Man(a1-?)]Man(b1-4)GlcNAc(b1-4)GlcNAc", "Man(a1-3)[Man(a1-6)]Man(b1-4)GlcNAc(b1-4)GlcNAc", count=True) == 1
    # Test with negation
    assert subgraph_isomorphism("Gal(b1-4)GlcNAc", "!Man(a1-3)GlcNAc")
    assert subgraph_isomorphism("Gal(b1-4)Gal", "!Gal(b1-4)Gal")
    # Test with termini constraints
    assert subgraph_isomorphism("Gal(b1-4)GlcNAc", "GlcNAc", termini_list=['terminal'])
    assert subgraph_isomorphism(glycan_to_nxGraph("Gal(b1-4)GlcNAc"), glycan_to_nxGraph("GlcNAc"), termini_list=['terminal'])
    # Test with narrow linkage ambiguity
    assert subgraph_isomorphism("Gal(b1-4)GlcNAc(b1-6)[Gal(b1-3)]GalNAc", "Gal(b1-3/4)GlcNAc") == True
    assert subgraph_isomorphism("Gal(a1-4)GlcNAc(b1-6)[Gal(b1-3)]GalNAc", "Gal(b1-3/4)GlcNAc") == False
    assert subgraph_isomorphism("Gal(b1-?)GlcNAc(b1-6)[Gal(b1-3)]GalNAc", "Gal(b1-3/4)GlcNAc") == True
    # Test with narrow monosaccharide ambiguity
    assert subgraph_isomorphism("Neu5Ac(a2-3)Gal(b1-3)[Neu5Ac(a2-6)]GalNAc", "Gal/Man(b1-3)GalNAc")
    assert not subgraph_isomorphism("Neu5Ac(a2-3)Gal(b1-3)[Neu5Ac(a2-6)]GalNAc", "Glc/Man(b1-3)GalNAc")
    # Test that 'O' only wildcards unknown PTM positions, so stated positions still have to agree
    assert not subgraph_isomorphism("Gal3S(b1-4)GlcNAc6S(b1-3)Gal(b1-4)GlcNAcOS", "Gal6S(b1-4)GlcNAcOS")
    assert subgraph_isomorphism("Gal3S(b1-4)GlcNAc6S(b1-3)Gal(b1-4)GlcNAcOS", "Gal3S(b1-4)GlcNAcOS")
    assert not subgraph_isomorphism(glycan_to_nxGraph("Gal3S(b1-4)GlcNAc6S(b1-3)Gal(b1-4)GlcNAcOS"), glycan_to_nxGraph("Gal6S(b1-4)GlcNAcOS"))
    assert subgraph_isomorphism("Gal3S(b1-4)GlcNAc6S(b1-3)Gal(b1-4)GlcNAcOS", "GalOS(b1-4)GlcNAcOS", count = True) == 1
    assert not get_match("Gal6S(b1-4)GlcNAcOS", "Gal3S(b1-4)GlcNAc6S(b1-3)Gal(b1-4)GlcNAcOS")
    assert _count_motifs([glycan_to_nxGraph("Gal3S(b1-4)GlcNAc6S"), glycan_to_nxGraph("Gal6S(b1-4)GlcNAc6S")], [glycan_to_nxGraph("Gal6S(b1-4)GlcNAcOS")]).tolist() == [[0], [1]]
    assert get_k_saccharides(["Man1P(a1-6)Man1P", "ManOP(a1-6)Man2P"], size = 2).loc[:, "ManOP(a1-6)Man2P"].tolist() == [0, 1]


def test_generate_graph_features():
    glycan = "Gal(b1-4)GlcNAc"
    features = generate_graph_features(glycan)
    assert isinstance(features, pd.DataFrame)
    assert len(features) == 1
    assert 'diameter' in features.columns
    assert 'branching' in features.columns
    assert 'avgDeg' in features.columns
    features = generate_graph_features("GalNAc", glycan_to_nxGraph("GalNAc"))


def test_generate_graph_features_shares_topologies():
    from glycowork.motif.graph import _glycan_features, _topology_features
    glycans = ["Gal(b1-4)GlcNAc(b1-3)[Fuc(a1-6)]Gal", "Gal(b1-4)Gal(b1-4)[Gal(b1-4)]Gal", "Gal(b1-4)[Fuc(a1-3)]GlcNAc(b1-3)Gal", "GalNAc", "{Neu5Ac(a2-?)}Gal(b1-3)GalNAc"]
    # a networkx graph is computed from scratch, a string from its cached topology
    fresh = pd.concat([generate_graph_features(glycan_to_nxGraph(g).copy()).set_axis([g]) for g in glycans])
    _topology_features.cache_clear()
    pd.testing.assert_frame_equal(annotate_dataset(glycans, feature_set = ['graph']), fresh, check_exact = True)
    assert _topology_features.cache_info().misses == 4  # the first two differ in labels only
    assert fresh.nbr_node_types.tolist() == [6, 2, 6, 1, 5]
    # editing a result leaves the cache alone
    _glycan_features(glycans[0])['N'] = -1
    assert generate_graph_features(glycans[0]).N.tolist() == [7]
    with pytest.raises(TypeError):
        _topology_features((0,), ())['N'] = -1
    # edge weights of a graph from outside still count
    weighted = glycan_to_nxGraph(glycans[0]).copy()
    nx.set_edge_attributes(weighted, 2, 'weight')
    assert generate_graph_features(weighted).dens.tolist() == [2 * fresh.dens.iloc[0]]
    network = generate_graph_features(nx.DiGraph([('a', 'b'), ('b', 'c')]), glycan_graph = False, label = 'net')
    assert network.index.tolist() == ['net'] and network.nbr_node_types.tolist() == [3]


def test_largest_subgraph():
    glycan1 = "Gal(b1-4)GlcNAc(b1-4)GlcNAc"
    glycan2 = "Man(a1-3)GlcNAc(b1-4)GlcNAc"
    result = largest_subgraph(glycan1, glycan2)
    assert "GlcNAc(b1-4)GlcNAc" in result
    assert largest_subgraph("Gal(b1-4)GlcNAc(b1-2)Man(a1-3)[Man(a1-6)]Man", "Gal(b1-4)GlcNAc(b1-2)Man(a1-6)Man") == "Gal(b1-4)GlcNAc(b1-2)Man"
    assert largest_subgraph("Fuc(a1-2)Gal", "Gal(a1-2)Gal") == "Gal"
    assert largest_subgraph("Gal(b1-?)GlcNAc(b1-3)Gal", "Gal(b1-4)GlcNAc(b1-3)Gal") == "Gal(b1-?)GlcNAc(b1-3)Gal"


def test_get_possible_topologies():
    glycan = "{Neu5Ac(a2-?)}Gal(b1-3)GalNAc"
    topologies = get_possible_topologies(glycan)
    topologies = get_possible_topologies(glycan, return_graphs=True)
    assert len(topologies) > 0
    assert all(isinstance(g, nx.Graph) for g in topologies)
    assert get_possible_topologies("{6S}Neu5Ac(a2-3)Gal(b1-3)[Neu5Ac(a2-6)]GalNAc")[0] == "Neu5Ac(a2-3)Gal6S(b1-3)[Neu5Ac(a2-6)]GalNAc"
    assert get_possible_topologies("{OS}Gal(b1-3)GalNAc") == ['GalOS(b1-3)GalNAc', 'Gal(b1-3)GalNAcOS']
    glycan = "{Gal(b1-4)[Fuc^(a1-3)]GlcNAc|GlcNAc(b1-4)[Fuc^(a1-6)]GlcNAc}Gal(b1-4)GlcNAc(b1-2)Man(a1-3)[Gal(b1-4)GlcNAc(b1-2)Man(a1-6)]Man(b1-4)GlcNAc(b1-4)GlcNAc"
    assert 'Gal(b1-4)GlcNAc(b1-2)Man(a1-3)[Gal(b1-4)GlcNAc(b1-2)Man(a1-6)]Man(b1-4)GlcNAc(b1-4)[Fuc(a1-6)]GlcNAc' in get_possible_topologies(glycan)
    assert get_possible_topologies("{Fuc(a1-?)}Gal(b1-?)GlcNAc", exhaustive = True) == ['Fuc(a1-?)Gal(b1-?)GlcNAc', 'Fuc(a1-?)[Gal(b1-?)]GlcNAc']
    placed = get_possible_topologies("{Fuc(a1-2)}{Neu5Ac(a2-3)}Gal(b1-4)GlcNAc(b1-2)Man(a1-3)[Gal(b1-4)GlcNAc(b1-2)Man(a1-6)]Man", return_graphs = True)[0]
    assert len(again := get_possible_topologies(placed)) == 2 and all('Neu5Ac' in t and 'Fuc' in t for t in again)
    # Placements never depend on the order the floating parts are written in, as a part may also go on another floating part
    core = "Gal(b1-4)GlcNAc(b1-2)Man(a1-3)[Man(a1-6)]Man(b1-4)GlcNAc(b1-4)GlcNAc"
    placements = []
    for glycan in ("{Fuc(a1-3)}{Gal(b1-4)GlcNAc(b1-2)}" + core, "{Gal(b1-4)GlcNAc(b1-2)}{Fuc(a1-3)}" + core):
        placed = [glycan]
        while any('{' in p for p in placed):
            placed = list(dict.fromkeys(t for p in placed for t in (get_possible_topologies(p, exhaustive = True) if '{' in p else [p])))
        placements.append(set(placed))
    assert placements[0] == placements[1] and len(placements[0]) == 54
    assert canonicalize_iupac("Gal(b1-4)GlcNAc(b1-2)Man(a1-3)[Gal(b1-4)[Fuc(a1-3)]GlcNAc(b1-2)Man(a1-6)]Man(b1-4)GlcNAc(b1-4)GlcNAc") in placements[0]
    assert get_possible_topologies("{Fuc(a1-3)}{Gal(b1-4)GlcNAc(b1-2)}" + core)[-1] == "{Fuc(a1-3)Gal(b1-4)GlcNAc(b1-2)}" + core
    assert len(set(topologies := get_possible_topologies("{Neu5Ac(a2-3)}{Gal(b1-4)GlcNAc(b1-?)}{Gal(b1-4)GlcNAc(b1-?)}" + core))) == len(topologies)
    # A modification at uncertain positions takes each residue at the positions modification_map allows there, unless all of them are taken
    assert get_possible_topologies("{3/6S}Gal(b1-4)GlcNAc") == ['Gal3/6S(b1-4)GlcNAc', 'Gal(b1-4)GlcNAc6S']
    assert get_possible_topologies("{3/6S}Neu5Ac(a2-3)Gal(b1-4)[Fuc(a1-6)]GlcNAc") == ['Neu5Ac(a2-3)Gal3/6S(b1-4)[Fuc(a1-6)]GlcNAc']
    with pytest.raises(ValueError, match="This glycan already has a defined topology; please don't use this function."):
        get_possible_topologies("Gal(b1-4)GlcNAc")


CORE_FUC_GCT = """RES
1b:x-dglc-HEX-1:5
2s:n-acetyl
3b:b-dglc-HEX-1:5
4s:n-acetyl
5b:b-dman-HEX-1:5
6b:a-dman-HEX-1:5
7b:b-dglc-HEX-1:5
8s:n-acetyl
9b:b-dgal-HEX-1:5
10b:a-dman-HEX-1:5
11b:b-dglc-HEX-1:5
12s:n-acetyl
13b:b-dgal-HEX-1:5
LIN
1:1d(2+1)2n
2:1o(4+1)3d
3:3d(2+1)4n
4:3o(4+1)5d
5:5o(3+1)6d
6:6o(2+1)7d
7:7d(2+1)8n
8:7o(4+1)9d
9:5o(6+1)10d
10:10o(2+1)11d
11:11d(2+1)12n
12:11o(4+1)13d
UND
UND1:100.0:100.0
ParentIDs:1
SubtreeLinkageID1:o(6+1)d
RES
14b:a-lgal-HEX-1:5|6:d"""
ANCHORED = "{Fuc^(a1-3)[Gal(b1-4)]GlcNAc|GlcNAc(b1-4)[Fuc^(a1-6)]GlcNAc}Gal(b1-4)GlcNAc(b1-2)Man(a1-3)[Man(a1-6)]Man(b1-4)GlcNAc(b1-4)GlcNAc"


def test_parse_floating_bit():
    fragment, anchors = parse_floating_bit(ANCHORED[1:ANCHORED.index('}')])
    assert fragment == "Fuc(a1-3/6)"  # Anchored bits degrade to the legacy form
    assert anchors == {'a1-3': 'Gal(b1-4)GlcNAc^', 'a1-6': 'GlcNAc(b1-4)GlcNAc^'}
    assert parse_floating_bit("Fuc(a1-3/6)") == ("Fuc(a1-3/6)", {})
    with pytest.raises(ValueError):
        parse_floating_bit("Fuc^(a1-3)[Gal(b1-4)]GlcNAc^")


def test_resolve_anchor():
    graph = glycan_to_nxGraph("Gal(b1-4)GlcNAc(b1-2)Man(a1-3)[Man(a1-6)]Man(b1-4)GlcNAc(b1-4)GlcNAc")
    assert len(resolve_anchor(graph, "GlcNAc(b1-4)GlcNAc^")) == 1
    assert len(resolve_anchor(graph, "Gal(b1-4)GlcNAc^")) == 1
    assert len(resolve_anchor(graph, "GlcNAc^")) == 3


def test_anchored_topologies():
    topologies = get_possible_topologies(ANCHORED)
    assert len(topologies) == 2
    assert "Gal(b1-4)GlcNAc(b1-2)Man(a1-3)[Man(a1-6)]Man(b1-4)GlcNAc(b1-4)[Fuc(a1-6)]GlcNAc" in topologies
    assert "Fuc(a1-3)[Gal(b1-4)]GlcNAc(b1-2)Man(a1-3)[Man(a1-6)]Man(b1-4)GlcNAc(b1-4)GlcNAc" in topologies


def test_anchored_canonicalization():
    assert canonicalize_iupac(ANCHORED) == ANCHORED
    swapped = "{GlcNAc(b1-4)[Fuc^(a1-6)]GlcNAc|Gal(b1-4)[Fuc^(a1-3)]GlcNAc}" + ANCHORED[ANCHORED.index('}')+1:]
    assert canonicalize_iupac(swapped) == ANCHORED  # Alternatives sort by attachment position, branches canonicalize
    with pytest.raises(ValueError):
        check_nomenclature("Fuc^(a1-3)Gal(b1-4)GlcNAc")
    with pytest.raises(ValueError):
        check_nomenclature("{Gal(b1-4)[Fuc^(a1-3)]GlcNAc|Gal(b1-4)GlcNAc}Gal(b1-4)GlcNAc")


def test_anchored_comparison():
    single = "{Fuc^(a1-3)[Gal(b1-4)]GlcNAc}Gal(b1-4)GlcNAc(b1-2)Man(a1-3)[Man(a1-6)]Man(b1-4)GlcNAc(b1-4)GlcNAc"
    assert not compare_glycans(ANCHORED, single)  # Different hypothesis sets are different glycans
    assert compare_glycans(single, "Fuc(a1-3)[Gal(b1-4)]GlcNAc(b1-2)Man(a1-3)[Man(a1-6)]Man(b1-4)GlcNAc(b1-4)GlcNAc")
    assert compare_glycans(ANCHORED, ANCHORED)
    many = "{Fuc^(a1-2)Gal(b1-4)GlcNAc|Fuc^(a1-3)[Gal(b1-4)]GlcNAc|GlcNAc(b1-4)[Fuc^(a1-6)]GlcNAc}" * 3 + "{Neu5Ac^(a2-3)Gal(b1-4)GlcNAc|Neu5Ac^(a2-6)Gal(b1-4)GlcNAc}" * 3 + "Gal(b1-4)GlcNAc(b1-2)[Gal(b1-4)GlcNAc(b1-4)]Man(a1-3)[Gal(b1-4)GlcNAc(b1-2)Man(a1-6)]Man(b1-4)GlcNAc(b1-4)GlcNAc"
    assert compare_glycans(many, many)


def test_open_modification_on_alditol():
    assert compare_glycans("Gal(b1-4)Glc3/6P-ol", "Gal(b1-4)Glc6P-ol")
    assert not compare_glycans("Gal(b1-4)Glc3/6P-ol", "Gal(b1-4)Glc4P-ol")
    assert not subgraph_isomorphism("Gal(b1-4)Glc3/6P-ol", "Gal(b1-4)Glc-ol")
    assert get_possible_monosaccharides("2,5-Anhydro-Man3/6S") == {"2,5-Anhydro-Man3S", "2,5-Anhydro-Man6S"}
    assert de_wildcard_glycoletter("Glc3/6P-ol") in {"Glc3P-ol", "Glc6P-ol"}


def test_glycoct_anchors():
    iupac = canonicalize_iupac(CORE_FUC_GCT)
    assert iupac.startswith("{GlcNAc(b1-4)[Fuc^(a1-6)]GlcNAc}")
    assert get_possible_topologies(iupac) == ["Gal(b1-4)GlcNAc(b1-2)Man(a1-3)[Gal(b1-4)GlcNAc(b1-2)Man(a1-6)]Man(b1-4)GlcNAc(b1-4)[Fuc(a1-6)]GlcNAc"]


def test_glycodraw_anchored():
    svg = GlycoDraw(ANCHORED, suppress = True).as_svg()
    assert svg.count('stroke-dasharray') == 2  # One dashed bond per candidate acceptor


def test_glycodraw_highlight_named_regex_motif():
    hm = "Man(a1-3)[Man(a1-6)]Man(a1-6)[Man(a1-3)]Man(b1-4)GlcNAc(b1-4)GlcNAc"
    # A named motif whose sequence is a glyco-regex has to be matched, not handed to subgraph isomorphism as a literal
    assert GlycoDraw(hm, highlight_motif = 'high_mannose', suppress = True).as_svg() != GlycoDraw(hm, suppress = True).as_svg()
    with pytest.warns(UserWarning):
        GlycoDraw("Gal(b1-4)GlcNAc", highlight_motif = 'high_mannose', suppress = True)
    with pytest.warns(UserWarning,
                      match = "nothing is highlighted"):  # a motif that does not occur must not silently gray out everything
        GlycoDraw("Gal(b1-4)GlcNAc", highlight_motif = 'LewisXX', suppress = True)


def test_glycodraw_refuses_a_glyco_regex_name():
    # Nglycan_hybrid names a family of structures, which can be highlighted but not drawn as one glycan
    with pytest.raises(ValueError, match = "glyco-regex"):
        GlycoDraw("Nglycan_hybrid", suppress = True)


def test_get_coordinates_and_labels_ring_and_amine_labels():
    # A furanose that get_core does not know keeps its ring in the symbol, not in a stray 'f' label
    main = get_coordinates_and_labels("L-Rhaf(a1-3)Altf(b1-4)Gal", highlight_motif = None)[0]
    assert main[0] == ['Gal', 'Altf', 'Rhaf'] and main[3] == ['', '', ''] and main[5] == ['', '', 'L-']
    # Text right after the amine of a HexN is its N-substituent, while a ring position or a uronic A is not
    main = get_coordinates_and_labels("GlcNS6S(a1-4)GlcN3S(a1-4)GlcNA", highlight_motif = None)[0]
    assert main[0] == ['GlcN'] * 3 and main[3] == ['A', '3S', 'NS6S']


@pytest.mark.parametrize("fragment", ["Man(b1-4)GlcNAc(b1-4)[Z(a1-6)]GlcNAc", "Gal(b1-4)[Y(a1-3/4)]GlcNAc(b1-2)Man", "Z(a1-2)Gal(b1-4)GlcNAc",
                                      "Gal(b1-4)GlcNAc(b1-2)Man(a1-3)[Gal(b1-4)[Y(a1-3)]GlcNAc(b1-2)Man(a1-6)]Man(b1-4)GlcNAc(b1-4)[Z(a1-6)]GlcNAc"])
def test_get_coordinates_and_labels_lost_fuc(fragment):
    # A Y/Z marker that replaced a Fuc sits where the Fuc sat, upright on its parent instead of splitting the chain, and keeps its own label
    intact = get_coordinates_and_labels(re.sub(r'[YZ]\(', 'Fuc(', fragment), None)
    lost = get_coordinates_and_labels(fragment, None)
    assert [d[1:3] for d in lost[:-1]] == [d[1:3] for d in intact[:-1]]
    labels = lost[0][0] + [s for d in lost[1:-1] for branch in d[0] for s in branch]
    assert sorted(s for s in labels if s in {'Y', 'Z'}) == sorted(re.findall(r'[YZ](?=\()', fragment))
    assert re.search(r'rotate\(-?90 ', GlycoDraw(fragment, suppress = True).as_svg())


def test_deduplicate_glycans():
    glycans = [
        "Gal(b1-4)[Fuc(a1-3)]GlcNAc",
        "Fuc(a1-3)[Gal(b1-4)]GlcNAc",
        "Man(a1-3)GlcNAc"
    ]
    result = deduplicate_glycans(glycans)
    assert len(result) == 2
    assert deduplicate_glycans(["Man(a1-3)GlcNAc"]) == ["Man(a1-3)GlcNAc"]
    anchored = "{Gal(b1-4)[Fuc^(a1-3)]GlcNAc|GlcNAc(b1-4)[Fuc^(a1-6)]GlcNAc}Gal(b1-4)GlcNAc(b1-2)Man(a1-3)[Man(a1-6)]Man(b1-4)GlcNAc(b1-4)GlcNAc"
    swapped = "{Gal(b1-4)[Fuc^(a1-3)]GlcNAc|GlcNAc(b1-4)[Fuc^(a1-6)]GlcNAc}Man(a1-6)[Gal(b1-4)GlcNAc(b1-2)Man(a1-3)]Man(b1-4)GlcNAc(b1-4)GlcNAc"
    assert len(deduplicate_glycans([anchored, swapped, "Man(a1-3)GlcNAc"])) == 2  # anchors defeat the canonical-string buckets, so every pair is compared
    each_more_specific = ["Neu5Ac(a2-3/6)Gal(b1-4)GlcNAc(b1-2)Man", "Neu5Ac(a2-3)Gal(b1-4)GlcNAc(b1-2/4)Man"]  # neither covers the other, so both stay
    assert sorted(deduplicate_glycans(each_more_specific)) == sorted(each_more_specific)


def test_try_string_conversion():
    assert try_string_conversion(glycan_to_nxGraph("Neu5Ac(a2-3)Gal(b1-3)[Neu5Ac(a2-6)]GalNAc")) == "Neu5Ac(a2-3)Gal(b1-3)[Neu5Ac(a2-6)]GalNAc"


def test_subgraph_isomorphism_with_negation():
    glycan = "Gal(b1-4)GlcNAc"
    motif = "!Man(a1-3)GlcNAc"
    # Should match since glycan doesn't contain Man(a1-3)GlcNAc
    assert subgraph_isomorphism_with_negation(glycan, motif)
    # Test with counting
    result, matches = subgraph_isomorphism_with_negation(glycan, motif, count=True, return_matches=True)
    assert isinstance(result, int)
    assert isinstance(matches, list)
    assert subgraph_isomorphism_with_negation("Neu5Ac(a2-3)Gal(b1-3)[Fuc(a1-4)]GlcNAc(b1-2)Man(a1-3)[Fuc(a1-3)[Gal(b1-4)]GlcNAc(b1-2)Man(a1-6)]Man(b1-4)GlcNAc(b1-4)GlcNAc", '!Neu5Ac(a2-?)Gal(?1-?)GlcNAc', return_matches=True) == (1, [[12, 13, 14]])
    assert subgraph_isomorphism_with_negation(
        "Neu5Ac(a2-3)Gal(b1-3)[Fuc(a1-4)]GlcNAc(b1-2)Man(a1-3)[Neu5Ac(a2-3)Gal(b1-4)GlcNAc(b1-2)Man(a1-6)]Man(b1-4)GlcNAc(b1-4)GlcNAc",
        'Neu5Ac(a2-?)!Gal(b1-4)GlcNAc', return_matches = True) == (1, [[0, 1, 2, 3, 6]])
    # A termini spec describes the full motif, so the negated residue's entry has to be dropped along with it
    assert not subgraph_isomorphism("Gal(b1-4)[Fuc(a1-3)]GlcNAc(b1-3)Gal", "Gal(b1-4)[!Fuc(a1-3)]GlcNAc",
                                    termini_list = ['terminal', 'flexible', 'flexible'])
    assert subgraph_isomorphism("Gal(b1-4)GlcNAc(b1-3)Gal", "Gal(b1-4)[!Fuc(a1-3)]GlcNAc",
                                termini_list = ['terminal', 'flexible', 'flexible'])
    # Glyco-regex matches are node lists as well
    assert subgraph_isomorphism("Fuc(a1-2)Gal(b1-4)GlcNAc", "rHex-HexNAc", return_matches = True) == (1, [[2, 3, 4]])
    internal = glycan_to_nxGraph("Gal(b1-4)!GlcNAc(b1-2)Man")  # an internal negated residue is wildcarded in the stub, since dropping it would disconnect the motif
    assert not subgraph_isomorphism_with_negation("Gal(b1-4)GlcNAc(b1-2)Man", internal)
    assert subgraph_isomorphism_with_negation("Gal(b1-4)Man(b1-2)Man", internal)


def test_categorical_node_match_wildcard():
    narrow_wildcard_list = {"Hex": ["Gal", "Glc", "Man"]}
    matcher = categorical_node_match_wildcard(
        'string_labels', 'unknown', narrow_wildcard_list, 'termini', 'flexible'
    )
    # Test wildcard matching
    assert matcher(
        {'string_labels': 'Hex', 'termini': 'terminal'},
        {'string_labels': 'Gal', 'termini': 'terminal'}
    )
    # Test exact matching
    assert matcher(
        {'string_labels': 'GlcNAc', 'termini': 'terminal'},
        {'string_labels': 'GlcNAc', 'termini': 'terminal'}
    )
    # Test flexible position
    assert matcher(
        {'string_labels': 'GlcNAc', 'termini': 'flexible'},
        {'string_labels': 'GlcNAc', 'termini': 'terminal'}
    )


def test_expand_termini_list():
    motif = "Gal(b1-4)GlcNAc"
    termini_list = ['t', 'i']  # terminal, internal
    result = expand_termini_list(motif, termini_list)
    assert len(result) == 3  # Two monosaccharides + one linkage
    assert 'terminal' in result
    assert 'internal' in result
    assert 'flexible' in result
    with pytest.raises(ValueError):  # a typo would otherwise never match anything
        subgraph_isomorphism("Gal(b1-4)GlcNAc", "Gal(b1-4)GlcNAc", termini_list = ['terminl', 'flexible'])


def test_ensure_graph():
    # Test with string input
    glycan = "Gal(b1-4)GlcNAc"
    result = ensure_graph(glycan)
    assert isinstance(result, nx.Graph)
    # Test with graph input
    G = nx.Graph()
    G.add_node(0, string_labels = "Gal")
    result = ensure_graph(G)
    assert result is G
    from glycowork.motif.graph import glycan_to_glycangraph, ptm_wildcard_for_graph
    assert isinstance(ensure_graph(glycan_to_glycangraph(glycan)), nx.DiGraph)
    assert generate_graph_features(glycan_to_glycangraph(glycan)).values.tolist() == generate_graph_features(glycan).values.tolist()
    assert graph_to_string(ptm_wildcard_for_graph(glycan_to_glycangraph('Gal3S(b1-4)GlcNAc'))) == 'GalOS(b1-4)GlcNAc'
    from glycowork.motif.graph import get_linkage_number
    plain = glycan_to_nxGraph('Gal6S(b1-4)GlcNAc')  # a networkx graph is wildcarded in place, keeping the stated PTM in 'ptm'
    assert ptm_wildcard_for_graph(plain) is plain and plain.nodes[0] == {'string_labels': 'GalOS', 'ptm': 'Gal6S'}
    assert [get_linkage_number(n, plain) for n in plain] == [float('inf'), 4, float('inf')]  # a monosaccharide node sorts last
    assert graph_to_string(glycan_to_glycangraph('Gal3S(b1-3)GalNAc')) == 'Gal3S(b1-3)GalNAc'  # the shared attribute dicts stay as they were
    # Anything else (a composition dict, a list of glycans, None) gets an actionable TypeError instead of "'dict' object has no attribute 'nodes'" deep inside
    for bad in ({'Hex': 5, 'HexNAc': 4}, ['Gal(b1-4)GlcNAc'], None):
        for call in (lambda: ensure_graph(bad), lambda: compare_glycans(bad, glycan), lambda: subgraph_isomorphism(bad, glycan),
                     lambda: subgraph_isomorphism(glycan, bad), lambda: get_terminal_structures(bad), lambda: annotate_glycan(bad)):
            with pytest.raises(TypeError, match = 'one glycan as an IUPAC-condensed string'):
                call()
    # The motif code's GlycanGraph holds what a networkx graph of the glycan holds, in the same order, also when converted from one
    for g, kwargs in (("Gal(b1-4)GlcNAc", {}), ("Fuc(a1-2)Gal(b1-3)[GlcNAc(b1-6)]GalNAc", {'termini': 'calc'}), ("Gal(b1-4)GlcNAc", {'termini': 'provided', 'termini_list': ['terminal', 'flexible']}),
                      ("{Neu5Ac(a2-3)}{Fuc(a1-3)}Gal(b1-4)GlcNAc", {}), ("{Fuc^(a1-6)GlcNAc|Fuc^(a1-3)GlcNAc}Man(a1-3)[Man(a1-6)]Man(b1-4)GlcNAc(b1-4)GlcNAc", {}), ("Gal(b1-4)", {})):
        slim, full = _glycan_graph(g, **kwargs), glycan_to_nxGraph(g, **kwargs)
        for s in (slim, _slim(full), _slim(full.copy())):
            assert list(s.nodes.items()) == list(full.nodes(data = True))
            assert s.succ == {n: tuple(full.successors(n)) for n in full} and s.pred == {n: tuple(full.predecessors(n)) for n in full}
            assert list(s) == list(full) and len(s) == len(full) and all(n in s for n in full)
    # Attribute dicts are shared between GlycanGraphs, so neither their methods nor editing a networkx graph may reach them
    slim = _glycan_graph(glycan)
    marked = slim.with_attr('string_labels', {0: 'Fuc'})
    assert marked.nodes[0]['string_labels'] == 'Fuc' and slim.nodes[0]['string_labels'] == 'Gal' and slim.subgraph({0, 1}).succ == {0: (), 1: (0,)} and slim.subgraph({0, 1}).pred == {0: (1,), 1: ()}
    H = glycan_to_nxGraph(glycan).copy()
    assert get_match('Gal-GlcNAc', H) == [glycan] and subgraph_isomorphism(H, 'Gal(b1-4)GlcNAc')
    H.nodes[0]['string_labels'] = 'Fuc'  # a networkx graph may change between calls, and is read afresh each time
    assert get_match('Gal-GlcNAc', H) == [] and graph_to_string(H) == 'Fuc(b1-4)GlcNAc' and not subgraph_isomorphism(H, 'Gal(b1-4)GlcNAc')
    assert _glycan_graph(glycan).nodes[0]['string_labels'] == 'Gal' and graph_to_string(glycan_to_nxGraph(glycan)) == glycan
    # Importing glycowork and drawing a glycan stay free of networkx, whereas the graphs users get stay networkx graphs
    code = "import sys; from glycowork import GlycoDraw; GlycoDraw('Neu5Ac(a2-3)Gal(b1-4)GlcNAc', suppress = True); print('networkx' in sys.modules)"
    assert subprocess.run([sys.executable, '-c', code], capture_output = True, text = True, stdin = subprocess.DEVNULL).stdout.strip() == 'False'
    assert all(isinstance(g, nx.DiGraph) for g in get_possible_topologies("{Fuc(a1-3)}Gal(b1-4)GlcNAc", return_graphs = True))
    # glycan_to_glycangraph is the public, read-only view: what glycan_to_nxGraph holds, shared between calls
    for g in ("Neu5Ac(a2-3)Gal(b1-4)GlcNAc", "{Fuc(a1-3)}Gal(b1-4)GlcNAc"):
        slim, full = glycan_to_glycangraph(g, termini = 'calc'), glycan_to_nxGraph(g, termini = 'calc')
        assert list(slim.nodes.items()) == list(full.nodes(data = True)) and slim.succ == {n: tuple(full.successors(n)) for n in full}
    assert glycan_to_glycangraph(glycan) is glycan_to_glycangraph(glycan) and graph_to_string(glycan_to_glycangraph(glycan)) == glycan


def test_possible_topology_check():
    float_glycan = "{Neu5Ac(a2-?)}Gal(b1-4)GlcNAc"
    glycans = [
        "Neu5Ac(a2-3)Gal(b1-4)GlcNAc",
        "Neu5Ac(a2-6)Gal(b1-4)GlcNAc",
        "Gal(b1-4)GlcNAc"
    ]
    matches = possible_topology_check(float_glycan, glycans)
    assert len(matches) == 2  # Should match first two glycans
    assert "Gal(b1-4)GlcNAc" not in matches
    assert possible_topology_check(float_glycan, glycans[0]) == [glycans[0]]


def test_annotate_glycan():
    glycan = "Gal(b1-4)GlcNAc"
    result = annotate_glycan(glycan)
    assert isinstance(result, pd.DataFrame)
    assert len(result) == 1
    assert result.index[0] == glycan
    # A custom motif table only needs name + sequence; missing termini_spec means no positional constraint
    custom = pd.DataFrame({'motif_name': ['LN', 'Sia'], 'motif': ['Gal(b1-4)GlcNAc', 'Neu5Ac(a2-3)Gal']})
    assert annotate_glycan("Neu5Ac(a2-3)Gal(b1-4)GlcNAc", motifs = custom).values.tolist() == [[1, 1]]
    assert annotate_dataset(["Neu5Ac(a2-3)Gal(b1-4)GlcNAc", glycan], motifs = custom).values.tolist() == [[1, 1],
                                                                                                          [1, 0]]
    # a reducing-end alditol counts like its sugar, as in annotate_dataset
    for reduced in ("Neu5Ac(a2-6)Gal(b1-4)GlcNAc(b1-4)GlcNAc-ol", "Xyl(b1-2)[Man(a1-3)][Man(a1-6)]Man(b1-4)GlcNAc(b1-4)[Fuc(a1-3)]GlcNAc-ol"):
        single = annotate_glycan(reduced)
        assert single.loc[reduced, 'Chitobiose'] == 1
        assert (single.loc[reduced].values == annotate_dataset([reduced], feature_set = ['known']).loc[reduced, single.columns].values).all()


@pytest.fixture
def test_glycans():
    return ['Gal(a1-4)Gal(b1-?)GlcNAc(b1-2)Man(a1-6)[Gal(b1-?)GlcNAc(b1-2)Man(a1-3)]Man(b1-4)GlcNAc(b1-4)GlcNAc', 'Fuc(a1-2)Gal(b1-4)GlcNAc(b1-3)[Fuc(a1-2)]Gal(b1-3)GlcNAc(b1-6)[Fuc(a1-2)Gal(b1-3)]GalNAc',
               'Gal(b1-4)GlcNAc(b1-2)Man(a1-?)[GlcNAc(b1-2)Man(a1-?)][GlcNAc(b1-4)]Man(b1-4)GlcNAc(b1-4)[Fuc(a1-6)]GlcNAc', 'Neu5Ac(a2-3)Gal(b1-4)GlcNAc(b1-3)[Gal(b1-3)GlcNAc(b1-6)]Gal(b1-4)Glc-ol',
               'Neu5Ac(a2-3)Gal(b1-4)GlcNAc(b1-2)Man(a1-3)[Neu5Ac(a2-3)Gal(b1-4)GlcNAc(b1-2)[Neu5Ac(a2-6)Gal(b1-4)GlcNAc(b1-6)]Man(a1-6)]Man(b1-4)GlcNAc(b1-4)GlcNAc',
               'Glc(a1-3)Man(a1-2)[GlcNAc(b1-6)]Man6P(a1-2)Man(a1-3)[Man(a1-2)Man(a1-3)[Man(a1-2)Man6P(a1-6)]Man(a1-6)]Man(b1-4)GlcNAc(b1-4)GlcNAc',
               'Neu5Ac(a2-3)[GalNAc(b1-4)]Gal(b1-4)GlcNAc(b1-6)[Gal(b1-3)]GalNAc', 'Neu5Ac(a2-?)GalNAc(b1-4)GlcNAc(b1-2)Man(a1-3)[Man(a1-?)Man(a1-6)]Man(b1-4)GlcNAc(b1-4)[Fuc(a1-6)]GlcNAc',
               'Fuc(a1-3)[Gal(b1-4)]GlcNAc(b1-2)Man(a1-3)[Gal(b1-4)GlcNAc(b1-2)[GlcNAc(b1-6)]Man(a1-6)]Man(b1-4)GlcNAc(b1-4)[Fuc(a1-6)]GlcNAc', 'Fuc2S4S(a1-3)Fuc2S4S(a1-3)Fuc2S4S',
               'Gal(b1-4)GlcNAc(b1-3)Gal(b1-4)GlcNAc(b1-3)Gal(b1-3)[Fuc(a1-2)Gal(b1-4)GlcNAc(b1-6)]GalNAc', 'Gal(b1-3)GalN2Suc-ol',
               'Gal(b1-4)GlcNAc(b1-3)Gal(b1-4)GlcNAc(b1-4)[Gal(b1-4)GlcNAc(b1-2)]Man(a1-3)[Gal(b1-4)GlcNAc(b1-2)Man(a1-6)]Man(b1-4)GlcNAc',
               'Gal(a1-3)Gal(b1-4)GlcNAc(b1-2)[Gal(b1-4)GlcNAc(b1-4)]Man(a1-3)[Gal(a1-3)Gal(b1-4)GlcNAc(b1-2)Man(a1-6)]Man(b1-4)GlcNAc(b1-4)[Fuc(a1-6)]GlcNAc',
               'Gal(b1-?)GlcNAc(b1-3)Gal(b1-?)[Fuc(a1-?)]GlcNAc6S(b1-3)[GlcNAc(b1-6)]GalNAc', 'Neu5Gc(a2-?)Gal(b1-4)GlcNAc(b1-2)Man(a1-6)[GlcNAc(?1-?)GlcNAc(b1-2)Man(a1-3)]Man(b1-4)GlcNAc(b1-4)[Fuc(a1-6)]GlcNAc',
               'Neu5Ac(a2-?)GalNAc(b1-4)GlcNAc(b1-2)Man(a1-?)[Man(a1-?)]Man(b1-4)GlcNAc(b1-4)[Fuc(a1-6)]GlcNAc', 'ManOP(a1-2)Man(a1-3)[Man(a1-3)[Man(a1-6)]Man(a1-6)]Man(b1-4)GlcNAc(b1-4)GlcNAc',
               'Gal(b1-4)GlcNAc(b1-6)[Gal3S(b1-3)]GalNAc', 'Neu5Ac(a2-3)Gal(b1-2)GlcNAc(b1-4)Man(a1-?)[Gal(b1-4)GlcNAc(b1-2)Man(a1-?)][GlcNAc(b1-4)]Man(b1-4)GlcNAc(b1-4)[Fuc(a1-6)]GlcNAc']


def test_size_branching_features(test_glycans):
    result = get_size_branching_features(test_glycans, n_bins=3)
    assert result.shape[1] == 6
    result = get_size_branching_features(test_glycans, n_bins=0)
    assert result.shape[1] == 2


def test_annotate_dataset(test_glycans):
    few_glycans = ["Gal(b1-4)GlcNAc", "Man(a1-3)GlcNAc"]
    # Test known motifs
    result = annotate_dataset(few_glycans, feature_set=['known', 'chemical'])
    assert isinstance(result, pd.DataFrame)
    assert len(result) == 2
    result = annotate_dataset(few_glycans+["{Fuc(a1-?)}Gal(b1-4)GlcNAc"], feature_set=['known'])
    assert isinstance(result, pd.DataFrame)
    assert len(result) == 3
    # Test graph features
    result = annotate_dataset(few_glycans, feature_set=['graph'])
    assert 'diameter' in result.columns
    assert 'branching' in result.columns
    result = annotate_dataset(test_glycans, feature_set=['size_branch'])
    assert result.shape[1] == 6
    result = annotate_dataset(test_glycans, feature_set=['custom', 'terminal2', 'terminal3'], custom_motifs=["Gal(b1-4)GlcNAc"])
    few_glycans = ["LacNAc", "Ma3(Ma6)Mb4GNb4GN;"]
    result = annotate_dataset(few_glycans, feature_set = ['exhaustive'])
    with pytest.raises(ValueError):
        annotate_dataset(few_glycans, feature_set = ['exhaustive', 'wrong'])
    # No glycans, or a composition dict, get an actionable error instead of a pandas shape error or 'Hex'/'HexNAc' rows
    for bad in ([], {'Hex': 5, 'HexNAc': 4}, None):
        with pytest.raises(ValueError, match = 'one or more glycans'):
            annotate_dataset(bad)
    assert "Oglycan_core6" not in annotate_dataset(["Fuc(a1-2)Gal(b1-3)GalNAc", "Gal(b1-3)[GlcNAc(b1-6)]GalNAc"],  condense=True).columns
    glycan = "{Gal(b1-4)[Fuc^(a1-3)]GlcNAc|GlcNAc(b1-4)[Fuc^(a1-6)]GlcNAc}Gal(b1-4)GlcNAc(b1-2)Man(a1-3)[Gal(b1-4)GlcNAc(b1-2)Man(a1-6)]Man(b1-4)GlcNAc(b1-4)GlcNAc"
    assert annotate_dataset([glycan], condense=True)["Terminal_LewisX"].values[0] > 0.5


def test_get_molecular_properties():
    glycans = ["Gal(b1-4)GlcNAc", "Neu4Ac5Ac7Ac9Ac(a2-6)Gal(b1-4)GlcNAc(b1-3)Gal(b1-4)Glc", "Glc6Madeup(b1-4)Glc"]
    result = get_molecular_properties(glycans, verbose=True, placeholder=True)
    assert isinstance(result, pd.DataFrame)
    assert 'molecular_weight' in result.columns
    # Every structural descriptor is derived from the glycan's own SMILES and reproduces PubChem exactly
    res = get_molecular_properties(["Gal(b1-4)Glc", "GlcNAc"])
    assert res.loc["Gal(b1-4)Glc", 'molecular_formula'] == 'C12H22O11'
    assert abs(res.loc["Gal(b1-4)Glc", 'molecular_weight'] - 342.30) < 0.01
    assert res.loc["Gal(b1-4)Glc", ['tpsa', 'h_bond_donor_count', 'h_bond_acceptor_count', 'rotatable_bond_count']].tolist() == [189.53, 8, 11, 4]
    assert res.loc["GlcNAc", ['tpsa', 'h_bond_donor_count', 'h_bond_acceptor_count', 'rotatable_bond_count']].tolist() == [119.25, 5, 6, 2]


def test_get_k_saccharides():
    glycans = ["Man(a1-3)[Man(a1-6)]Man(b1-4)GlcNAc(b1-4)[Fuc(a1-6)]GlcNAc"]
    # a sialic acid of known linkage in a composition counts by its linkage and as its residue
    comp = get_k_saccharides(['H5N4F1E1L1', 'H5N4E2'], up_to = True, size = 1)
    assert comp[['Neu5Ac_a2-6', 'Neu5Ac_a2-3', 'Neu5Ac']].values.tolist() == [[1, 1, 2], [2, 0, 2]]
    # a composition's dHex is Fuc and its sialic acids Sia, as a structure's are, unless the dataset's structures carry another deoxyhexose
    k = get_k_saccharides(['Fuc(a1-2)Gal(b1-3)GalNAc', 'Neu5Ac(a2-6)GalNAc', 'Neu5Gc(a2-6)GalNAc', 'H1N2F1A1'], up_to = True, size = 1)
    assert k.loc[3, ['dHex', 'Fuc', 'Neu5Ac', 'Sia']].tolist() == [1, 1, 1, 1] and (k['dHex'] == k['Fuc']).all() and (k['Sia'] >= k['Neu5Ac']).all()
    assert get_k_saccharides(['Rha(a1-2)Gal', 'H2F1'], up_to = True, size = 1).loc[1, ['dHex', 'Rha']].tolist() == [1, 0]
    # Test basic functionality
    result = get_k_saccharides(glycans, size=2)
    assert isinstance(result, pd.DataFrame)
    result = get_k_saccharides(glycans, size = 2, terminal=True)
    assert isinstance(result, pd.DataFrame)
    # Test with up_to=True
    result = get_k_saccharides(glycans, size=2, up_to=True)
    assert isinstance(result, pd.DataFrame)
    assert len(result.columns) > 0
        # Simple glycan
    result = get_k_saccharides(["Gal(b1-4)Gal(b1-4)GlcNAc"], just_motifs=True)[0]
    assert "Gal(b1-4)GlcNAc" in result
    # Branched glycan
    result = get_k_saccharides(["Gal(b1-4)[Fuc(a1-3)]GlcNAc"], just_motifs=True)[0]
    assert "Gal(b1-4)GlcNAc" in result
    assert "Fuc(a1-3)GlcNAc" in result
    result = get_k_saccharides(["Fuc(a1-2)Gal(b1-3)[Fuc(a1-2)Gal(b1-4)[Fuc(a1-3)]GlcNAc(b1-6)]GalNAc"], just_motifs=True)[0]
    assert "Fuc(a1-3)GlcNAc" in result
    assert "Gal(b1-4)Fuc" not in result
    assert "Gal(b1-3)GalNAc" in result
    assert "Gal(b1-3)Fuc" not in result
    result = get_k_saccharides(["Neu5Ac(a2-3)Gal(b1-4)[Fuc(a1-3)]GlcNAc(b1-2)[Neu5Ac(a2-3)Gal(b1-4)GlcNAc(b1-4)]Man(a1-3)[Neu5Ac(a2-3)Gal(b1-4)[Fuc(a1-3)]GlcNAc(b1-2)[Neu5Ac(a2-3)Gal(b1-4)GlcNAc(b1-6)]Man(a1-6)][GlcNAc(b1-4)]Man(b1-4)GlcNAc(b1-4)[Fuc(a1-6)]GlcNAc"], just_motifs=True)[0]
    assert "Fuc(a1-3)GlcNAc" in result
    assert "Man(a1-3)Man" in result
    assert "Man(a1-3)GlcNAc" not in result
    assert "Gal(b1-4)Fuc" not in result
    assert "GlcNAc(b1-2)Neu5Ac" not in result
    assert not any('[' in k for k in result)
    result = get_k_saccharides(["GlcNAc(b1-2)[GlcNAc(b1-4)][GlcNAc(b1-6)]GalNAc"], just_motifs=True)[0]
    assert "GlcNAc(b1-2)GalNAc" in result
    assert "GlcNAc(b1-4)GalNAc" in result
    assert "GlcNAc(b1-6)GalNAc" in result
    assert "GlcNAc(b1-2)GlcNAc" not in result
    assert get_k_saccharides(['Gal(b1-3)GalNAc'], size=3, just_motifs=True) == []
    few_glycans = ["LacNAc", "Ma3(Ma6)Mb4GNb4GN;"]
    result = get_k_saccharides(few_glycans, just_motifs=True)
    try:
        get_k_saccharides(pd.DataFrame(), just_motifs=True)
        return False
    except TypeError:
        pass
    result = get_k_saccharides(["NeuGc1Hex4HexNAc3deHex1", "Fuc(a1-2)Gal(b1-3)Gal"], up_to=True)
    assert "NeuGc1Hex4HexNAc3deHex1" not in result.columns
    glycans = [
        "Neu5Ac(a2-3)Gal(b1-3)[Neu5Ac(a2-6)]GalNAc",
        "Neu5Gc(a2-8)Neu5Ac(a2-3)Gal(b1-3)GalNAc",
        "Neu5Gc(a2-6)GalNAc",
        "Neu5Ac(a2-6)GalNAc"
    ]
    res = unwrap(get_k_saccharides(glycans, size=2, up_to=True, just_motifs=True))
    assert "Sia" in res
    assert "Gal(b1-4)Gal" in get_k_saccharides(["{Gal(b1-4)Gal}{GlcNAc(b1-3)}Neu5Gc(a2-8)Neu5Ac(a2-3)Gal(b1-3)GalNAc"], just_motifs=True)[0]
    assert 'b1-3/4' not in \
           get_k_saccharides(["{3/6S}Neu5Ac(a2-3)[GalNAc(b1-4)]Gal(b1-3/4)GlcNAc(b1-6)[Gal(b1-3)]GalNAc"], up_to = True,
                             just_motifs = True)[0]
    assert get_k_saccharides(["Fuc(a1-2)Gal(b1-3)GalNAc", "dHex(a1-3)GlcNAc(b1-4)GlcNAc"], up_to = True)[
               "dHex"].sum() == 2
    assert get_k_saccharides("Gal(b1-4)GlcNAc(b1-2)Man", size = 2).equals(get_k_saccharides(["Gal(b1-4)GlcNAc(b1-2)Man"], size = 2))  # a bare string is one glycan


def test_get_terminal_structures():
    glycan = "Man(b1-4)GlcNAc(b1-4)[Fuc(a1-6)]GlcNAc"
    # Test size=1
    result = get_terminal_structures(glycan, size=1)
    assert isinstance(result, list)
    assert "Man(b1-4)" in result[0]
    # Test size=2
    result = get_terminal_structures(glycan, size=2)
    assert isinstance(result, list)
    assert "Man(b1-4)GlcNAc(b1-4)" in result
    result = get_terminal_structures(glycan, size=3)
    assert "Man(b1-4)GlcNAc(b1-4)GlcNAc" in result


def test_create_correlation_network():
    data = pd.DataFrame({
        'glycan1': [1, 2, 3],
        'glycan2': [1, 2, 3],
        'glycan3': [-1, -2, -3]
    })
    clusters = create_correlation_network(data, 0.9)
    assert isinstance(clusters, list)
    assert isinstance(clusters[0], set)
    assert len(clusters) > 0


def test_group_glycans_core():
    glycans = ["GlcNAc(b1-6)GalNAc", "Gal(b1-3)GalNAc"]
    p_values = [0.01, 0.02]
    glycan_groups, _ = group_glycans_core(glycans, p_values)
    assert "core2" in glycan_groups
    assert "core1" in glycan_groups
    assert len(glycan_groups["core2"]) == 1
    assert len(glycan_groups["core1"]) == 1


def test_group_glycans_sia_fuc():
    glycans = ["Neu5Ac(a2-3)Gal", "Fuc(a1-3)GlcNAc", "Gal(b1-4)GlcNAc", "Fuc(a1-2)[Neu5Ac(a2-3)]Gal"]
    p_values = [0.01, 0.02, 0.03, 0.01]
    glycan_groups, _ = group_glycans_sia_fuc(glycans, p_values)
    assert "Sia" in glycan_groups
    assert "Fuc" in glycan_groups
    assert "rest" in glycan_groups


def test_group_glycans_N_glycan_type():
    glycans = [
        "Neu5Ac(a2-3)Gal(b1-4)GlcNAc(b1-2)Man(a1-3)[GlcNAc(b1-2)Man(a1-6)]Man(b1-4)GlcNAc(b1-4)GlcNAc",  # complex
        "Man(a1-2)Man(a1-2)Man(a1-3)[Man(a1-2)Man(a1-3)[Man(a1-2)Man(a1-6)]Man(a1-6)]Man(b1-4)GlcNAc(b1-4)GlcNAc",  # high mannose
        "Neu5Ac(a2-3)Gal(b1-4)GlcNAc(b1-2)Man(a1-3)[Man(a1-3)[Man(a1-6)]Man(a1-6)]Man(b1-4)GlcNAc(b1-4)GlcNAc",  # hybrid
        "Man(b1-4)GlcNAc(b1-4)GlcNAc"  # other
    ]
    p_values = [0.01, 0.02, 0.03, 0.01]
    glycan_groups, _ = group_glycans_N_glycan_type(glycans, p_values)
    assert "complex" in glycan_groups
    assert "high_man" in glycan_groups
    assert "rest" in glycan_groups


def test_Lectin():
    lectin = Lectin(
        abbr=["WGA"],
        name=["Wheat Germ Agglutinin"],
        specificity={
            "primary": {"GlcNAc": []},
            "secondary": {},
            "negative": {}
        }
    )

    # Test basic attributes
    assert lectin.abbr == ["WGA"]
    assert lectin.name == ["Wheat Germ Agglutinin"]
    # Test binding check
    result = lectin.check_binding("GlcNAc(b1-4)GlcNAc")
    assert result in [0, 1, 2]
    result = lectin.get_all_binding_motifs()
    lectin.show_info()


def test_load_lectin_lib():
    lectin_lib = load_lectin_lib()
    assert isinstance(lectin_lib, dict)
    assert all(isinstance(v, Lectin) for v in lectin_lib.values())


def test_create_lectin_and_motif_mappings():
    lectin_lib = load_lectin_lib()
    lectin_list = ["WGA", "ConA", "wrong"]
    lectin_mapping, motif_mapping = create_lectin_and_motif_mappings(
        lectin_list, lectin_lib
    )
    assert isinstance(lectin_mapping, dict)
    assert isinstance(motif_mapping, dict)
    lectin_mapping, motif_mapping = create_lectin_and_motif_mappings(["WGA", "WGA", "ConA"], lectin_lib)  # a repeated lectin updates its own motif entries instead of adding new ones
    assert set(lectin_mapping) == {"WGA", "ConA"} and motif_mapping["GlcNAc(b1-4)"] == {"WGA": 0}


def test_get_glycan_similarity():
    assert get_glycan_similarity("Neu5Ac(a2-3)Gal(b1-3)[Neu5Ac(a2-6)]GalNAc",
                                 "Neu5Ac(a2-6)Gal(b1-3)[Neu5Ac(a2-6)]GalNAc") > get_glycan_similarity(
        "Neu5Ac(a2-3)Gal(b1-3)[Neu5Ac(a2-6)]GalNAc", "Neu5Gc(a2-6)Gal(b1-3)[Neu5Gc(a2-6)]GalNAc")
    # Graphs are accepted just like strings
    assert get_glycan_similarity(glycan_to_nxGraph("Neu5Ac(a2-3)Gal(b1-4)GlcNAc"),
                                 glycan_to_nxGraph("Gal(b1-4)GlcNAc")) == get_glycan_similarity(
        "Neu5Ac(a2-3)Gal(b1-4)GlcNAc", "Gal(b1-4)GlcNAc")


def test_lectin_motif_scoring():
    lectin_lib = load_lectin_lib()
    lectin_mapping = {"WGA": 0, "ConA": 1}
    motif_mapping = {"GlcNAc": {"WGA": 0, "ConA": 1}}
    lectin_scores = {"WGA": 1.0, "ConA": -0.5}
    idf = {"WGA": 1.0, "ConA": 1.0}
    result = lectin_motif_scoring(
        lectin_mapping, motif_mapping, lectin_scores,
        lectin_lib, idf
    )
    assert isinstance(result, pd.DataFrame)
    assert "motif" in result.columns
    assert "score" in result.columns


def test_deduplicate_motifs():
    data = pd.DataFrame({
        'sample1': [1, 1],
        'sample2': [2, 2]
    }, index=['motif1', 'motif2'])
    result = deduplicate_motifs(data)
    assert isinstance(result, pd.DataFrame)
    assert len(result) <= len(data)
    # A glyco-regex spells its own syntax with '?' and '/', which must not be counted as linkage ambiguity
    assert _motif_ambiguity('high_mannose')[0] == 0
    assert _motif_ambiguity('high_mannose') < _motif_ambiguity('Neu5Ac(a2-3/6)Gal')
    assert _motif_ambiguity('QuiNAc(b1-3)Gal') < _motif_ambiguity('dHexNAc(b1-3)Gal')  # dHexNAc is a class wildcard, not dHex followed by text


def test_quantify_motifs():
    df = pd.DataFrame({
        'sample1': [1, 2],
        'sample2': [2, 3]
    })
    glycans = ["Gal(b1-4)GlcNAc", "Man(a1-3)GlcNAc"]
    result = quantify_motifs(
        df, glycans, feature_set=['exhaustive'],
        remove_redundant=True
    )
    assert isinstance(result, pd.DataFrame)
    assert len(result.columns) > 0
    # compositions have no structural motifs, so their monosaccharides are quantified whatever the feature set
    with pytest.warns(UserWarning, match = "Compositions carry no structural motifs"):
        comp = quantify_motifs(df, glycans = ['H5N4', 'H5N4F1'], feature_set = ['known'])
    # (a composition's dHex is Fuc, and the identical dHex row is merged into it)
    assert comp.to_dict('index') == {'Hex': {'sample1': 15, 'sample2': 25}, 'HexNAc': {'sample1': 12, 'sample2': 20}, 'Fuc': {'sample1': 2, 'sample2': 3}}


def test_quantify_motifs_auto_glycans():
    df = pd.DataFrame({
        'glycan': ["Gal(b1-4)GlcNAc", "Man(a1-3)GlcNAc"],
        'sample1': [1, 2],
        'sample2': [2, 3]
    })
    result = quantify_motifs(df, feature_set=['exhaustive'])
    assert isinstance(result, pd.DataFrame)
    assert len(result.columns) > 0
    assert quantify_motifs(df.set_index('glycan'), feature_set = ['exhaustive']).equals(result)


def test_quantify_motifs_uncertain_topology():
    # Uncertain topologies annotate fractionally, and a motif whose every hit is fractional must still carry abundance instead of collapsing to an all-zero row, which log2 turns into -inf and which then degenerates every downstream correlation
    uncertain = "{Fuc(a1-3/6)}Gal(b1-4)GlcNAc(b1-2)Man(a1-3)[Man(a1-6)]Man(b1-4)GlcNAc(b1-4)GlcNAc"
    df = pd.DataFrame({'glycan': ["Gal(b1-4)GlcNAc", "Man(a1-3)GlcNAc", uncertain],
                       'sample1': [1.0, 2.0, 3.0], 'sample2': [2.0, 3.0, 4.0]})
    result = quantify_motifs(df, feature_set=['known'], remove_redundant=False)
    assert not (result == 0).all(axis=1).any()
    df[['sample1', 'sample2']] = np.log2(df[['sample1', 'sample2']] / 10)
    result = quantify_motifs(df, feature_set=['known'], remove_redundant=False)
    assert np.isfinite(result.values).all()


def test_quantify_motifs_no_glycans_numeric():
    df = pd.DataFrame({
        'sample1': [1, 2],
        'sample2': [2, 3]
    })
    with pytest.raises(ValueError, match="glycans must be provided"):
        quantify_motifs(df, feature_set=['exhaustive'])


def test_count_unique_subgraphs_of_size_k():
    glycan = "Man(a1-2)Man(a1-2)Man(a1-3)[Man(a1-2)Man(a1-3)[Man(a1-2)Man(a1-6)]Man(a1-6)]Man(b1-4)GlcNAc(b1-4)GlcNAc"
    graph = glycan_to_nxGraph(glycan)
    # Test size 2
    result = count_unique_subgraphs_of_size_k(graph, size=2)
    assert isinstance(result, dict)
    assert len(result) > 0
    # Test terminal only
    result = count_unique_subgraphs_of_size_k(graph, size=2, terminal=True)
    assert isinstance(result, dict)


def test_get_minimal_ksaccharide_ambiguity_from_glycans():
    out = get_minimal_ksaccharide_ambiguity(['Gal(b1-4)GlcNAc', 'Gal(b1-3)GlcNAc'])
    assert isinstance(out, dict) and out


def test_count_motifs_counts_as_subgraph_isomorphism():
    glycans = ["GlcNAc(b1-2)[GlcNAc(b1-4)][GlcNAc(b1-6)]Man", "GlcNAc(b1-2)[GlcNAc(b1-?)]Man", "GlcNAc(b1-2)Man", "Gal(b1-4)Gal(b1-4)Gal(b1-4)Gal", "Fuc(a1-2)Gal(b1-4)[Fuc(a1-3)]GlcNAc(b1-6)[Gal(b1-3)]GalNAc",
               "Gal(b1-4)[Fuc(a1-3)]GlcNAc(b1-6)[Gal(b1-4)[Fuc(a1-3)]GlcNAc(b1-3)]Gal(b1-4)Glc", "Gal6S(b1-4)GlcNAcOS(b1-3)Gal3S(b1-4)GlcNAc", "{Fuc(a1-3)}{Neu5Ac(a2-3)}Gal(b1-4)GlcNAc(b1-3)Gal", "Fuc"]
    # equal and overlapping branches, wildcards, unknown PTM positions, floating parts, and negated leaves, inner residues, roots, and several residues
    motifs = ["GlcNAc(b1-?)[GlcNAc(b1-?)]Man", "GlcNAc(b1-2)[GlcNAc(b1-?)]Man", "HexNAc(b1-?)[Monosaccharide(?1-?)][GlcNAc(b1-6)]Man", "Gal(b1-4)Gal", "Gal(b1-4)[Fuc(a1-3)]GlcNAc", "GalOS(b1-4)GlcNAc", "Gal6S(b1-4)GlcNAc6S", "{Fuc(a1-3)}Gal(b1-4)GlcNAc", "Fuc",
              "!Fuc(a1-2)Gal(b1-4)[Fuc(a1-3)]GlcNAc", "!Gal(b1-4)Gal(b1-4)Gal", "GlcNAc(b1-2)[!GlcNAc(b1-4)]Man", "Gal(b1-4)!GlcNAc", "Fuc(a1-?)!Gal(b1-4)GlcNAc", "!Fuc(a1-2)Gal(b1-4)[!Fuc(a1-3)]GlcNAc"]
    for position in ('flexible', 'terminal', 'internal'):  # of each motif's first residue
        specs = [[position] + ['flexible'] * motif.count('(') for motif in motifs]
        graphs, gmotifs = [_glycan_graph(g, termini = 'calc') for g in glycans], [_glycan_graph(m, termini = 'provided', termini_list = s) for m, s in zip(motifs, specs)]
        expected = [[subgraph_isomorphism(g, m, termini_list = s, count = True) for m, s in zip(gmotifs, specs)] for g in graphs]
        assert _count_motifs(graphs, gmotifs, termini_list = specs).tolist() == expected
        assert any(map(any, expected))
        # graphs built without positions get them, as in subgraph_isomorphism
        assert _count_motifs(list(map(glycan_to_nxGraph, glycans)), list(map(glycan_to_nxGraph, motifs)), termini_list = specs).tolist() == expected
    assert _count_motifs([_glycan_graph("")], gmotifs[:1], termini_list = specs[:1]).tolist() == [[0]]
    assert _count_motifs(graphs[:2], []).shape == (2, 0)


def test_annotate_glycan_topology_uncertainty():
    glycan = "{Neu5Ac(a2-?)}Fuc(a1-3)[Gal(b1-4)]GlcNAc"
    result = annotate_glycan_topology_uncertainty(glycan)
    assert isinstance(result, pd.DataFrame)
    assert len(result) == 1
    assert result.index[0] == glycan
    custom = pd.DataFrame({'motif_name': ['LewisX'], 'motif': ['Fuc(a1-3)[Gal(b1-4)]GlcNAc']})
    assert annotate_glycan_topology_uncertainty(glycan, motifs = custom).loc[glycan, 'LewisX'] == 1
    # a graph without terminal/internal positions counts like its string, and annotate_dataset like both
    glycan = "{Fuc(a1-2)}Gal(b1-4)GlcNAc(b1-3)Gal(b1-4)GlcNAc"
    result = annotate_glycan_topology_uncertainty(glycan)
    assert (annotate_glycan_topology_uncertainty(glycan_to_nxGraph(glycan)).values == result.values).all()
    assert (annotate_dataset([glycan, "Gal(b1-4)GlcNAc"], feature_set = ['known']).loc[glycan, result.columns].values == result.values).all()


def test_preprocess_pattern():
    # Test basic pattern splitting
    assert preprocess_pattern("Hex-HexNAc") == ["Hex-HexNAc"]
    # Test pattern with quantifiers
    assert preprocess_pattern("Hex-[HexNAc|Fuc]{1,2}-Gal") == ["Hex", "[HexNAc|Fuc]{1,2}", "Gal"]
    # Test wildcard replacement
    assert preprocess_pattern("Hex-.-Gal") == ['Hex-Monosaccharide-Gal']
    # Test empty pattern
    assert preprocess_pattern("") == []
    # A '(?' that is neither a lookahead nor a lookbehind
    with pytest.raises(ValueError):
        preprocess_pattern("(?Hex)-Gal")


def test_compile_component():
    # The motifs a match holds one of, and how often the chunk occurs
    for chunk, motifs, low, high, absent in [("Hex", ["Hex"], 1, 1, False), ("Gala6-Gal", ["Gal(a1-6)Gal"], 1, 1, False), ("Manb4", ["Man(b1-4)"], 1, 1, False),
                                             ("Neu5Aca3-Gal", ["Neu5Ac(a2-3)Gal"], 1, 1, False), ("Neu5Ac(a1-3)Gal", ["Neu5Ac(a2-3)Gal"], 1, 1, False),
                                             ("[Hex|Fuc]{1,2}", ["Hex", "Fuc"], 1, 2, False), ("([Hex|Fuc])*", ["Hex", "Fuc"], 0, None, False),
                                             ("([Fuc(a1-3)|Gal(b1-4)]){2}", ["Fuc(a1-3)", "Gal(b1-4)"], 2, 2, False), ("([!Fuca3]){1}", ["Fuc(a1-3)"], 1, 1, True),
                                             ("[Gal-([Fuca3])-GlcNAc]+", ["Gal(?1-?)[Fuc(a1-3)]GlcNAc"], 1, None, False), ("[Gal-[Fuc]?-GlcNAc]", [], 1, 1, False)]:
        c = compile_component(chunk)
        assert (c['motifs'], c['min'], c['max'], c['absent']) == (motifs, low, high, absent)


def test_get_match_notations():
    glycan = "Neu5Ac(a2-3)Gal(b1-4)[Fuc(a1-3)]GlcNAc(b1-3)Gal(b1-4)Glc"
    lex = ["Fuc(a1-3)[Gal(b1-4)]GlcNAc"]
    # Every way to write a Lewis X means the same
    for pattern in ["Galb4-([Fuca3]){1}-GlcNAc", "Galb4-([Fuca3])-GlcNAc", "Galb4-(Fuca3)-GlcNAc", "Gal(b1-4)[Fuc(a1-3)]GlcNAc", "Gal(b1-4)-([Fuc(a1-3)])-GlcNAc", "Galb1-4(Fuca1-3)GlcNAc",
                    "Gal\u03b24 \u2013 ([Fuc\u03b13]) \u2013 GlcNAc", "r Galb4 - ([Fuca3]) - GlcNAc", "<LewisX>", "<lewisx>"]:
        assert get_match(pattern, glycan) == lex
    assert get_match("<LewisX>b3-Gal", glycan) == ["Fuc(a1-3)[Gal(b1-4)]GlcNAc(b1-3)Gal"]
    assert get_match("<Terminal_LewisX>", glycan) == [] and get_match("<Internal_LewisX>", glycan) == lex  # with the positions of the motif list
    with pytest.raises(ValueError):
        get_match("<LewisXX>", glycan)
    # Ketoses link from C2, whichever way their linkage is written
    assert get_match("Kdoa4-Kdo", "Kdo(a2-4)Kdo") == get_match("Kdo(a2-4)-Kdo", "Kdo(a2-4)Kdo") == ["Kdo(a2-4)Kdo"]
    assert get_match(".a3-Gal", glycan) == ["Neu5Ac(a2-3)Gal"]
    # A final ? is the unknown position of a linkage or a quantifier, depending on what is a residue
    assert get_match("Rhaa?-Rha", "Rha(a1-3)Rha") == get_match("Rha??-Rha", "Rha(a1-3)Rha") == get_match("Rha?-Rha", "Rha(a1-3)Rha") == ["Rha(a1-3)Rha"]
    assert get_match("Rhab?-Rha", "Rha(a1-3)Rha") == [] and get_match("Fuca3?-GlcNAc", "Gal(b1-4)GlcNAc") == ["GlcNAc"]


def test_get_match_groups():
    lacnac = "Gal(b1-4)GlcNAc(b1-3)Gal(b1-4)GlcNAc(b1-3)Gal(b1-4)GlcNAc"
    poly_lex = "Gal(b1-4)[Fuc(a1-3)]GlcNAc(b1-3)Gal(b1-4)[Fuc(a1-3)]GlcNAc(b1-3)Gal(b1-4)Glc"
    tetra = "GlcNAc(b1-2)[GlcNAc(b1-4)]Man(a1-3)[GlcNAc(b1-2)[GlcNAc(b1-6)]Man(a1-6)]Man(b1-4)GlcNAc"
    # Quantifiers have no upper limit of their own, and can follow a bare residue
    polysia = "(a2-8)".join(["Neu5Ac"] * 12)
    assert get_match("[Neu5Ac]{2,}", polysia) == get_match("Neu5Ac+", polysia) == get_match("[Neu5Ac]{12}", polysia) == [polysia]
    assert get_match("[Neu5Ac]{13,}", polysia) == []
    assert get_match("[Galb4-GlcNAc]{3}", lacnac) == [lacnac]
    # Groups and branches nest
    assert [m.count("Fuc") for m in get_match("[Galb4-([Fuca3])-GlcNAcb3]{2,}-Gal", poly_lex)] == [2]
    assert [m.count("GlcNAc") for m in get_match("GlcNAcb2-([GlcNAcb4])-Mana3-([GlcNAcb2-([GlcNAcb6])-Mana6])-Manb4", tetra)] == [4]
    # A pattern can start or end with branches, which come with the residue they hang off
    assert get_match("([GlcNAc]){2}-Mana3", tetra) == ["GlcNAc(b1-2)[GlcNAc(b1-4)]Man"]
    assert get_match("([Fuca3])-GlcNAc", "Fuc(a1-3)[Gal(b1-4)]GlcNAc") == ["Fuc(a1-3)GlcNAc"]
    assert get_match("Galb4-([Fuca3])", "Fuc(a1-3)[Gal(b1-4)]GlcNAc") == ["Fuc(a1-3)[Gal(b1-4)]GlcNAc"]
    assert len(get_match("([!Fuca3])-GlcNAc", "Fuc(a1-3)[Gal(b1-4)]GlcNAc(b1-4)GlcNAc")) == 1
    # Alternatives need no quantifier, can be wildcards, share a linkage behind the bracket, and the longest one counts
    assert get_match("[Hex|Fuc]-HexNAc", "Gal(b1-4)GlcNAc") == get_match("[Man|Gal]b4-GlcNAc", "Gal(b1-4)GlcNAc") == ["Gal(b1-4)GlcNAc"]
    assert get_match("[Gal|Man]b3-GlcNAc", "Gal(b1-4)GlcNAc") == []
    assert get_match("[Neu5Ac|Neu5Ac-Gal]", "Neu5Ac(a2-3)Gal(b1-4)GlcNAc") == ["Neu5Ac(a2-3)Gal"]
    # An excluded class excludes all of its members
    assert get_match("[^Gal|Man]-GlcNAc", "Gal(b1-4)GlcNAc") == [] and get_match("[^Gal|Man]-GlcNAc", "Fuc(a1-3)GlcNAc") == ["Fuc(a1-3)GlcNAc"]
    # Nested unbounded quantifiers stay cheap
    big = max((g for g in df_glycan.glycan if g.count("(") < 60), key = len)
    for pattern in ["[[Hex]+]+", "[.]*-[.]*-[.]*", "[.-([.]){0,}]+-.$"]:
        assert get_match(pattern, big)


def test_get_match_lazy_quantifiers():
    glycan = "Neu5Ac(a2-3)Gal(b1-4)GlcNAc(b1-2)Man(a1-3)Man(b1-4)GlcNAc"
    # A lazy quantifier takes as few as the rest of the pattern allows, a greedy one as many
    assert get_match("Neu5Ac-[.]*?-Man", glycan) == ["Neu5Ac(a2-3)Gal(b1-4)GlcNAc(b1-2)Man"]
    assert get_match("Neu5Ac-[.]*-Man", glycan) == ["Neu5Ac(a2-3)Gal(b1-4)GlcNAc(b1-2)Man(a1-3)Man"]
    assert get_match("GlcNAc-([Fuc]){0,1}?-GlcNAc", "GlcNAc(b1-4)[Fuc(a1-6)]GlcNAc") == ["GlcNAc(b1-4)GlcNAc"]


def test_get_match_nodes():
    glycan = "Neu5Ac(a2-3)Gal(b1-4)[Fuc(a1-3)]GlcNAc"
    assert get_match("Galb4-([Fuca3])-GlcNAc", glycan, return_matches = "nodes") == [[2, 3, 4, 5, 6]]
    assert get_match_batch(".-GlcNAc", [glycan, "Gal"], return_matches = "nodes") == [[[2, 3, 6], [4, 5, 6]], []]


def test_get_match():
    # Test exact match
    pattern = "Hex-HexNAc"
    glycan = "Gal(b1-4)GlcNAc"
    assert get_match(pattern, glycan, return_matches=False) is True
    # Test no match
    pattern = "Hex-Hex-Hex"
    glycan = "Gal(b1-4)GlcNAc"
    assert get_match(pattern, glycan, return_matches=False) is False
    # Test no match with positions
    pattern = "'^HexNAc-HexNAc"
    glycan = "Gal(b1-4)GlcNAc(b1-4)GlcNAc"
    with pytest.warns(UserWarning):  # the stray quote leaves "'HexNAc" as an unknown glycoletter
        assert get_match(pattern, glycan, return_matches = False) is False
    # Test pattern with quantifier
    pattern = "Hex-[HexNAc]{1,2}"
    glycan = "Gal(b1-4)GlcNAc(b1-4)GlcNAc"
    assert get_match(pattern, glycan, return_matches=False) is True
    # Test graph as input
    pattern = "Hex-[HexNAc]{1,2}"
    glycan = "Gal(b1-4)GlcNAc(b1-4)GlcNAc"
    assert get_match(pattern, glycan_to_nxGraph(glycan), return_matches=False) is True
    # Test other nomenclature as input
    pattern = "Hex-[HexNAc]{1,2}"
    assert get_match(pattern, "β-D-Galp-(1→4)-β-D-GlcpNAc-(1→", return_matches=False) is True
    # Complex cases
    pattern = "r[Sia]{,1}-Monosaccharide-([dHex]){,1}-Monosaccharide(?=-Mana6-Monosaccharide)"
    result = get_match(pattern, "GalNAc(b1-4)GlcNAc(b1-2)Man(a1-3)[Gal(b1-4)GlcNAc(b1-2)Man(a1-6)]Man(b1-4)GlcNAc(b1-4)GlcNAc")
    assert result == ['Gal(b1-4)GlcNAc']
    result = get_match(pattern, "GalNAc(b1-4)GlcNAc(b1-2)Man(a1-3)[GalNAc(b1-4)GlcNAc(b1-2)Man(a1-6)]Man(b1-4)GlcNAc(b1-4)GlcNAc")
    assert result == ['GalNAc(b1-4)GlcNAc']
    result = get_match(pattern, "GalNAc(b1-4)GlcNAc(b1-2)Man(a1-3)[Neu5Ac(a2-6)GalNAc(b1-4)GlcNAc(b1-2)Man(a1-6)]Man(b1-4)GlcNAc(b1-4)GlcNAc")
    assert result == ['Neu5Ac(a2-6)GalNAc(b1-4)GlcNAc']
    result = get_match(pattern, "GalNAc(b1-4)GlcNAc(b1-2)Man(a1-3)[Neu5Gc(a2-6)GalNAc(b1-4)[Fuc(a1-3)]GlcNAc(b1-2)Man(a1-6)]Man(b1-4)GlcNAc(b1-4)GlcNAc")
    assert result == ['Neu5Gc(a2-6)GalNAc(b1-4)[Fuc(a1-3)]GlcNAc']
    pattern = "r[Sia]{,1}-[.]{,1}-([dHex]){,1}-.b3(?=-GalNAc)"
    assert get_match(pattern, "Gal(b1-4)GlcNAc(b1-6)[Gal(b1-3)]GalNAc") == ['Gal']
    assert get_match(pattern, "Neu5Gc(a2-3)Gal(b1-3)[Gal(b1-4)GlcNAc(b1-6)]GalNAc") == ["Neu5Gc(a2-3)Gal"]
    assert get_match("Hex-HexNAc-([Hex|Fuc])?-HexNAc", "GalNAc(b1-4)GlcNAc(b1-2)Man(a1-3)[Neu5Gc(a2-6)GalNAc(b1-4)[Fuc(a1-3)]GlcNAc(b1-2)Man(a1-6)]Man(b1-4)GlcNAc(b1-4)[Fuc(a1-6)]GlcNAc") == ["Man(b1-4)GlcNAc(b1-4)[Fuc(a1-6)]GlcNAc"]
    assert get_match("Hex-HexNAc-([Hex|Fuc])*-HexNAc", "GalNAc(b1-4)GlcNAc(b1-2)Man(a1-3)[Neu5Gc(a2-6)GalNAc(b1-4)[Fuc(a1-3)]GlcNAc(b1-2)Man(a1-6)]Man(b1-4)GlcNAc(b1-4)[Fuc(a1-6)]GlcNAc") == ["Man(b1-4)GlcNAc(b1-4)[Fuc(a1-6)]GlcNAc"]
    assert get_match(".-.-([Hex|Fuc])+-.", "GalNAc(b1-4)GlcNAc(b1-2)Man(a1-3)[Neu5Gc(a2-6)GalNAc(b1-4)[Fuc(a1-3)]GlcNAc(b1-2)Man(a1-6)]Man(b1-4)GlcNAc(b1-4)[Fuc(a1-6)]GlcNAc") == ['Neu5Gc(a2-6)GalNAc(b1-4)[Fuc(a1-3)]GlcNAc', 'Man(b1-4)GlcNAc(b1-4)[Fuc(a1-6)]GlcNAc', 'GlcNAc(b1-2)Man(a1-3)[Man(a1-6)]Man', 'GlcNAc(b1-2)Man(a1-6)[Man(a1-3)]Man']
    assert get_match("Fuc-Galb3/4-([Hex|Fuc])*-HexNAc", "Fuc(a1-2)Gal(b1-?)[Fuc(a1-?)]GlcNAc(b1-6)[Gal(b1-3)]GalNAc") == ["Fuc(a1-2)Gal(b1-?)[Fuc(a1-?)]GlcNAc"]
    assert get_match("Fuc-([^Gal])+-GlcNAc", "Fuc(a1-3)[GlcNAc(b1-4)]GlcNAc") == ['Fuc(a1-3)[GlcNAc(b1-4)]GlcNAc']
    assert get_match("Fuc-([^Gal])+-GlcNAc", "Neu5Ac(a2-3)Gal(b1-4)[Fuc(a1-3)]GlcNAc(b1-2)Man(a1-3)[Fuc(a1-3)[Gal(b1-4)]GlcNAc(b1-2)Man(a1-6)]Man(b1-4)GlcNAc(b1-4)GlcNAc") == []
    assert get_match(".-HexNAc$", "Neu5Ac(a2-3)Gal(b1-3)[Fuc(a1-4)]GlcNAc(b1-2)Man(a1-3)[Fuc(a1-3)[Gal(b1-4)]GlcNAc(b1-2)Man(a1-6)]Man(b1-4)GlcNAc(b1-4)GlcNAc") == ['GlcNAc(b1-4)GlcNAc']
    assert get_match("!Neu5Ac-Gal-GlcNAc", "Neu5Ac(a2-3)Gal(b1-3)[Fuc(a1-4)]GlcNAc(b1-2)Man(a1-3)[Fuc(a1-3)[Gal(b1-4)]GlcNAc(b1-2)Man(a1-6)]Man(b1-4)GlcNAc(b1-4)GlcNAc") == ["Gal(b1-4)GlcNAc"]
    assert get_match("Hex-HexNAc-([Hex|Fuc]){1,2}-HexNAc(?=-HexNAc)", "Neu5Ac(a2-3)Gal(b1-4)[Fuc(a1-3)]GlcNAc(b1-2)Man(a1-3)[Fuc(a1-3)[Gal(b1-4)]GlcNAc(b1-2)Man(a1-6)]Man(b1-4)GlcNAc(b1-4)[Fuc(a1-6)]GlcNAc(b1-4)GlcNAc") == ['Man(b1-4)GlcNAc(b1-4)[Fuc(a1-6)]GlcNAc']
    assert get_match("Hex-HexNAc-([Hex|Fuc]){1,2}-HexNAc(?=-HexNAc)", "Neu5Ac(a2-3)Gal(b1-4)[Fuc(a1-3)]GlcNAc(b1-2)Man(a1-3)[Fuc(a1-3)[Gal(b1-4)]GlcNAc(b1-2)Man(a1-6)]Man(b1-4)GlcNAc(b1-4)[Fuc(a1-3)][Fuc(a1-6)]GlcNAc(b1-4)GlcNAc") == ['Man(b1-4)GlcNAc(b1-4)[Fuc(a1-3)][Fuc(a1-6)]GlcNAc']
    assert get_match("Hex-HexNAc-([Hex|Fuc]){1,2}-HexNAc(?!-HexNAc)", "Neu5Ac(a2-3)Gal(b1-4)[Fuc(a1-3)]GlcNAc(b1-2)Man(a1-3)[Fuc(a1-3)[Gal(b1-4)]GlcNAc(b1-2)Man(a1-6)]Man(b1-4)GlcNAc(b1-4)[Fuc(a1-3)][Fuc(a1-6)]GlcNAc") == ['Man(b1-4)GlcNAc(b1-4)[Fuc(a1-3)][Fuc(a1-6)]GlcNAc']
    assert get_match("(?<=Xyl-)Hex-HexNAc-([Hex|Fuc]){1,2}-HexNAc", "Neu5Ac(a2-3)Gal(b1-4)[Fuc(a1-3)]GlcNAc(b1-2)Man(a1-3)[Fuc(a1-3)[Gal(b1-4)]GlcNAc(b1-2)Man(a1-6)][Xyl(b1-2)]Man(b1-4)GlcNAc(b1-4)[Fuc(a1-3)]GlcNAc") == ['Man(b1-4)GlcNAc(b1-4)[Fuc(a1-3)]GlcNAc']
    assert get_match("(?<!Xyl-)Hex-HexNAc-([Hex|Fuc]){1,2}-HexNAc", "Neu5Ac(a2-3)Gal(b1-4)[Fuc(a1-3)]GlcNAc(b1-2)Man(a1-3)[Fuc(a1-3)[Gal(b1-4)]GlcNAc(b1-2)Man(a1-6)]Man(b1-4)GlcNAc(b1-4)[Fuc(a1-3)]GlcNAc") == ['Man(b1-4)GlcNAc(b1-4)[Fuc(a1-3)]GlcNAc']
    # Internal anchor %
    assert get_match("Hex%", "Neu5Ac(a2-3)Gal(b1-4)GlcNAc(b1-2)Man(a1-3)[Man(a1-6)]Man(b1-4)GlcNAc") == ['Gal', 'Man', 'Man']
    # Exact occurrence {N}
    assert get_match("[HexNAc]{2}", "Gal(b1-4)GlcNAc(b1-4)GlcNAc") == ['GlcNAc(b1-4)GlcNAc']
    assert get_match("[HexNAc]{3}", "Gal(b1-4)GlcNAc(b1-4)GlcNAc") == []
    # Open-ended quantifiers
    assert get_match("[HexNAc]{2,}", "Gal(b1-4)GlcNAc(b1-4)GlcNAc(b1-4)GlcNAc") == ['GlcNAc(b1-4)GlcNAc(b1-4)GlcNAc']
    assert get_match("[Hex]{,2}", "Gal(b1-4)GlcNAc(b1-4)GlcNAc") == ['Gal']
    # Lazy quantifiers
    assert get_match("Hex-[HexNAc]{1,2}?", "Gal(b1-4)GlcNAc(b1-4)GlcNAc") == ['Gal(b1-4)GlcNAc']
    assert get_match("Hex-[HexNAc]*?", "Gal(b1-4)GlcNAc(b1-4)GlcNAc") == ['Gal']
    assert get_match("Hex-[HexNAc]+?", "Gal(b1-4)GlcNAc(b1-4)GlcNAc") == ['Gal(b1-4)GlcNAc']
    # Linkage shorthand
    assert get_match("Mana6-Man", "Man(a1-3)[Man(a1-6)]Man(b1-4)GlcNAc") == ['Man(a1-6)Man']
    assert get_match("Mana3-Man", "Man(a1-3)[Man(a1-6)]Man(b1-4)GlcNAc") == ['Man(a1-3)Man']
    assert get_match("Galb4-GlcNAc", "Gal(b1-4)GlcNAc(b1-2)Man") == ['Gal(b1-4)GlcNAc']
    # Sialic acid linkage correction
    assert get_match("Neu5Aca3-Gal", "Neu5Ac(a2-3)Gal(b1-4)GlcNAc") == ['Neu5Ac(a2-3)Gal']
    assert get_match("Neu5Aca6-Gal", "Neu5Ac(a2-3)Gal(b1-4)GlcNAc") == []
    # Three-way alternatives
    assert get_match("[Gal|Man|Fuc]-HexNAc", "Gal(b1-4)GlcNAc") == ['Gal(b1-4)GlcNAc']
    assert get_match("[Gal|Man|Fuc]-HexNAc", "Fuc(a1-3)GlcNAc") == ['Fuc(a1-3)GlcNAc']
    # Dot wildcard as primary feature
    assert get_match(".-.", "Gal(b1-4)GlcNAc") == ['Gal(b1-4)GlcNAc']
    assert get_match(".-.-.", "Gal(b1-4)GlcNAc") == []
    # Full match with ^ and $
    assert get_match("^Hex-HexNAc$", "Gal(b1-4)GlcNAc", return_matches = False) is True
    assert get_match("^Hex-HexNAc$", "Gal(b1-4)GlcNAc(b1-4)GlcNAc", return_matches = False) is False
    # Multiple independent matches
    result = get_match("Hex-HexNAc",
                       "Gal(b1-4)GlcNAc(b1-2)Man(a1-3)[Gal(b1-4)GlcNAc(b1-2)Man(a1-6)]Man(b1-4)GlcNAc(b1-4)GlcNAc")
    assert result == ['Gal(b1-4)GlcNAc', 'Gal(b1-4)GlcNAc', 'Man(b1-4)GlcNAc']
    # Cases where no match is present
    assert get_match("Fuc-([^Gal])+-GlcNAc", "Neu5Ac(a2-3)Gal(b1-4)[Fuc(a1-3)]GlcNAc(b1-2)Man(a1-3)[Fuc(a1-3)[Fuc(a1-2)Gal(b1-4)]GlcNAc(b1-2)Man(a1-6)]Man(b1-4)GlcNAc(b1-4)GlcNAc") == []
    assert get_match("Man-HexNAc", "Gal(b1-4)GlcNAc(b1-6)[Gal(b1-3)]GalNAc") == []
    assert get_match("Hex-HexNAc-([Hex|Fuc]){1,2}-HexNAc(?=-HexNAc)", "Neu5Ac(a2-3)Gal(b1-4)[Fuc(a1-3)]GlcNAc(b1-2)Man(a1-3)[Fuc(a1-3)[Gal(b1-4)]GlcNAc(b1-2)Man(a1-6)]Man(b1-4)GlcNAc(b1-4)[Fuc(a1-6)]GlcNAc") == []
    assert get_match("Hex-HexNAc-([Hex|Fuc]){1,2}-HexNAc(?!-HexNAc)", "Neu5Ac(a2-3)Gal(b1-4)[Fuc(a1-3)]GlcNAc(b1-2)Man(a1-3)[Fuc(a1-3)[Gal(b1-4)]GlcNAc(b1-2)Man(a1-6)]Man(b1-4)GlcNAc(b1-4)[Fuc(a1-3)][Fuc(a1-6)]GlcNAc(b1-4)GlcNAc") == []
    assert get_match("(?<=Xyl-)Hex-HexNAc-([Hex|Fuc]){1,2}-HexNAc", "Neu5Ac(a2-3)Gal(b1-4)[Fuc(a1-3)]GlcNAc(b1-2)Man(a1-3)[Fuc(a1-3)[Gal(b1-4)]GlcNAc(b1-2)Man(a1-6)]Man(b1-4)GlcNAc(b1-4)[Fuc(a1-3)]GlcNAc") == []
    assert get_match("(?<!Xyl-)Hex-HexNAc-([Hex|Fuc]){1,2}-HexNAc", "Neu5Ac(a2-3)Gal(b1-4)[Fuc(a1-3)]GlcNAc(b1-2)Man(a1-3)[Fuc(a1-3)[Gal(b1-4)]GlcNAc(b1-2)Man(a1-6)][Xyl(b1-2)]Man(b1-4)GlcNAc(b1-4)[Fuc(a1-3)]GlcNAc") == []


def test_motif_to_regex():
    # Test simple motif conversion
    motif = "Gal(b1-4)GlcNAc"
    pattern = motif_to_regex(motif)
    assert isinstance(pattern, str)
    assert get_match(pattern, motif, return_matches=False) is True
    # Test motif with branch
    motif = "Gal(b1-4)GlcNAc(b1-2)[Fuc(a1-6)]Man"
    pattern = motif_to_regex(motif)
    assert isinstance(pattern, str)
    assert get_match(pattern, motif, return_matches=False) is True


def test_compile_pattern():
    assert compile_pattern("r[Sia]{,1}-[.]{,1}-([dHex]){,1}-.b3(?=-GalNAc)") == ['[Sia]{,1}', '[Monosaccharide]{,1}', '([dHex]){,1}', 'Monosaccharideb3(?=-GalNAc)']


def test_get_match_batch():
    glycan_list = ["Gal(b1-4)GlcNAc(b1-6)[Gal(b1-3)]GalNAc", "Gal(b1-4)GlcNAc"]
    pattern = "r[Sia]{,1}-[.]{,1}-([dHex]){,1}-.b3(?=-GalNAc)"
    assert len(get_match_batch(pattern, glycan_list)) == 2
    with pytest.raises(ValueError):  # the failing glycan is named in the error
        get_match_batch(pattern, [12])
    with pytest.raises(ValueError):  # several glycans at once is what get_match_batch is for
        get_match(pattern, 12)
    assert get_match(pattern, nx.DiGraph()) == []
    assert get_match(pattern, nx.DiGraph(), return_matches = False) is False
    # A single glycan is not iterated character by character
    assert get_match_batch("Neu5Ac-Gal", "Neu5Ac(a2-3)Gal") == [["Neu5Ac(a2-3)Gal"]]
    # IUPAC written without parentheses is canonicalized first
    assert get_match("Neu5Ac-Gal", "Neu5Aca2-3Galb1-4GlcNAc") == ["Neu5Ac(a2-3)Gal"]


def test_explain_match():
    glycan = "Neu5Ac(a2-3)Gal(b1-4)GlcNAc(b1-2)Man(a1-3)[Gal(b1-4)[Fuc(a1-3)]GlcNAc(b1-2)Man(a1-6)]Man(b1-4)GlcNAc(b1-4)[Fuc(a1-6)]GlcNAc"
    out = explain_match("Hex-HexNAc-([dHex]){1}-Hex", glycan)
    assert list(out['chunk']) == ['Hex-HexNAc', '([dHex]){1}', 'Hex']
    assert list(out['matches']) == ['Hex(?1-?)HexNAc', 'dHex', 'Hex']
    assert list(out['branch']) == [False, True, False]
    assert all(n > 0 for n in out['hits_in_glycan'])
    # a chunk that cannot be satisfied shows up as zero hits
    out = explain_match("Hex-HexNAc-([Xyl]){1}-Hex", glycan)
    assert list(out['hits_in_glycan'])[1] == 0
    assert get_match("Hex-HexNAc-([Xyl]){1}-Hex", glycan) == []
    # modifiers are reported per chunk
    out = explain_match("(?<!Neu5Ac-)Galb4-([Fuca3]){1}-GlcNAc$", glycan)
    assert list(out['lookaround']) == ['?<!:Neu5Ac', '', '']
    assert list(out['position']) == ['', '', 'end']
    assert list(out['occurrences']) == ['1-1', '1-1', '1-1']
    assert explain_match("Galb3-([!GlcNAcb6]){1}-GalNAc", "Gal(b1-3)GalNAc")['hits_in_glycan'][1] == 'asserts absence'
    # where a pattern stops matching although each of its chunks occurs
    out = explain_match("Neu5Aca3-Gal-([Fuc])+-GlcNAcb2-Mana3", glycan = glycan)
    assert list(out['matches_so_far']) == [1, 0, 0] and all(n > 0 for n in out['hits_in_glycan'])
    # a pattern can be explained without a glycan
    out = explain_match("Hex-([Fuc])+-[HexNAc|Hex]")
    assert list(out['occurrences']) == ['1-1', '1+', '1-1'] and 'hits_in_glycan' not in out.columns


def test_get_match_malformed_patterns():
    glycan = "Gal(b1-4)GlcNAc(b1-2)Man"
    for pattern in ["Hex-[HexNAc", "Hex-HexNAc]", "[]", "Hex-[HexNAc]{2,1}", "Hex-[Hex|]-HexNAc", "Hex-HexNAc(?=)",
                    "Hex{a}", "Hex|HexNAc", "Hex-*-HexNAc", "[^Neu5Ac-Gal]-GlcNAc", "Hex-HexNAc-^", "?"]:
        with pytest.raises(ValueError):
            get_match(pattern, glycan)
    # a quantifier can follow a bare residue
    assert get_match("Hex{1,2}-HexNAc", glycan) == get_match("Hex+-HexNAc", glycan) == get_match("Hex*-HexNAc", glycan) == ["Gal(b1-4)GlcNAc"]
    # an unknown glycoletter is suspicious but not fatal
    with pytest.warns(UserWarning, match = "<LewisX> instead of LewisX"):
        get_match("LewisX", glycan)
    with pytest.warns(UserWarning, match = "HexNAc instead of HexNac"):
        assert get_match("Hex-HexNac", glycan) == []


def test_motif_to_regex_dangling_linkage():
    # A motif can end in a linkage, which puts a linkage rather than a monosaccharide at the root
    assert motif_to_regex("Fuc(a1-3)[Gal(b1-4)]GlcNAc(b1-?)") == "Fuca3-([Galb4]){1}-GlcNAcb?"
    assert motif_to_regex("Man(a1-3)[Man(a1-6)]Man(b1-4)") == "Mana3-([Mana6]){1}-Manb4"
    assert get_match("Fuca3-([Galb4]){1}-GlcNAcb?",
                     "Neu5Ac(a2-3)Gal(b1-4)[Fuc(a1-3)]GlcNAc(b1-2)Man(a1-3)[Man(a1-6)]Man(b1-4)GlcNAc(b1-4)GlcNAc") == [
        'Fuc(a1-3)[Gal(b1-4)]GlcNAc']


def test_get_match_branch_position():
    # Branch groups must not depend on where the branch lands in the canonical numbering
    lex = motif_to_regex("Gal(b1-4)[Fuc(a1-3)]GlcNAc")
    for glycan in ["Gal(b1-4)[Fuc(a1-3)]GlcNAc", "Fuc(a1-3)[Gal(b1-4)]GlcNAc",
                   "Gal(b1-4)[Fuc(a1-3)]GlcNAc(b1-2)Man(a1-3)[GlcNAc(b1-2)Man(a1-6)]Man(b1-4)GlcNAc(b1-4)[Fuc(a1-6)]GlcNAc"]:
        assert get_match(lex, glycan, return_matches = False) is True
    assert get_match(lex, "Gal(b1-4)GlcNAc", return_matches = False) is False
    # Two branch groups hanging off the same residue
    assert get_match("Xylb2-([Mana3]){1}-([Mana6]){1}-Manb4-GlcNAcb4-GlcNAc",
                     "Xyl(b1-2)[Man(a1-3)][Man(a1-6)]Man(b1-4)GlcNAc(b1-4)GlcNAc", return_matches = False) is True
    # A branch group holding more than one residue
    assert get_match("Galb3-([Sia(a2-6)]){1}-GalNAc", "Gal(b1-3)[Neu5Ac(a2-6)]GalNAc") == ['Gal(b1-3)[Neu5Ac(a2-6)]GalNAc']


def test_get_match_lookarounds():
    glycan = "Neu5Ac(a2-3)Gal(b1-4)[Fuc(a1-3)]GlcNAc(b1-2)Man(a1-3)[Fuc(a1-3)[Gal(b1-4)]GlcNAc(b1-2)Man(a1-6)][Xyl(b1-2)]Man(b1-4)GlcNAc(b1-4)[Fuc(a1-3)]GlcNAc"
    # Every lookaround on a chunk has to hold, not just the first one
    assert get_match("(?<=Xyl-)Hex(?=-HexNAc)-HexNAc-([Hex|Fuc]){1,2}-HexNAc", glycan, return_matches = False) is True
    assert get_match("(?<=Xyl-)Hex(?=-Neu5Ac)-HexNAc-([Hex|Fuc]){1,2}-HexNAc", glycan, return_matches = False) is False
    assert get_match("(?<=Fuc-)Hex(?=-HexNAc)-HexNAc-([Hex|Fuc]){1,2}-HexNAc", glycan, return_matches = False) is False
    assert get_match("(?<=Xyl-)Hex(?!-Neu5Ac)-HexNAc-([Hex|Fuc]){1,2}-HexNAc", glycan, return_matches = False) is True
    # A lookaround can bind to a branch group instead of a plain chunk
    assert preprocess_pattern("(?<!HexNAc-)Mana3-(?<!HexNAc-)([Mana6]){1}-Manb4") == [
        '(?<!HexNAc-)Mana3', '(?<!HexNAc-)([Mana6]){1}', 'Manb4']
    high_man = "(?<!HexNAc-)Mana3-(?<!HexNAc-)([Mana6]){1}-Manb4-GlcNAcb4-GlcNAc"
    assert get_match(high_man, "Man(a1-2)Man(a1-3)[Man(a1-6)]Man(b1-4)GlcNAc(b1-4)GlcNAc", return_matches = False) is True
    assert get_match(high_man, "GlcNAc(b1-2)Man(a1-3)[Man(a1-6)]Man(b1-4)GlcNAc(b1-4)GlcNAc", return_matches = False) is False
    assert get_match(high_man, "Man(a1-3)[GlcNAc(b1-2)Man(a1-6)]Man(b1-4)GlcNAc(b1-4)GlcNAc", return_matches = False) is False


def test_get_match_negation():
    # [^X] is negation, not a start anchor
    assert get_match("Fuc-([^Gal])+-GlcNAc", "Fuc(a1-3)[GlcNAc(b1-4)]GlcNAc") == ['Fuc(a1-3)[GlcNAc(b1-4)]GlcNAc']
    assert get_match("Fuc-([^Gal])+-GlcNAc", "Fuc(a1-3)[Gal(b1-4)]GlcNAc") == []
    # ! asserts absence whether or not a linkage is spelled out, so the branch it bans is no part of the match
    assert get_match("Fuc-([!Gal])+-GlcNAc", "Fuc(a1-3)[GlcNAc(b1-4)]GlcNAc") == ['Fuc(a1-3)GlcNAc']
    assert get_match("Fuc-([!Gal])+-GlcNAc", "Fuc(a1-3)[Gal(b1-4)]GlcNAc") == []
    assert get_match("Galb4-([!Fuc])-GlcNAc", "Gal(b1-4)GlcNAc", return_matches = False) is True
    assert get_match("Galb4-([!.])-GlcNAc", "Gal(b1-4)[Man(a1-2)]GlcNAc", return_matches = False) is False
    # [^X] takes a residue that is none of its names, also when a linkage is spelled out
    assert get_match("Galb4-([^Fuc(a1-3)])-GlcNAc", "Gal(b1-4)GlcNAc", return_matches = False) is False
    assert get_match("Galb4-([^Fuc(a1-3)])-GlcNAc", "Gal(b1-4)[Man(a1-2)]GlcNAc", return_matches = False) is True
    # A negated chunk that spells out its linkage asserts absence instead of consuming a residue
    core1 = motif_to_regex("Gal(b1-3)[!GlcNAc(b1-6)]GalNAc")
    assert get_match(core1, "Gal(b1-3)GalNAc", return_matches = False) is True
    assert get_match(core1, "Gal(b1-3)[GlcNAc(b1-6)]GalNAc", return_matches = False) is False
    # the residue the positive part already consumed cannot double as the forbidden one
    assert get_match(motif_to_regex("GlcNAc(b1-3)[!GlcNAc(b1-6)]GalNAc"),
                     "Fuc(a1-?)Gal(b1-?)GlcNAc(b1-?)[Gal(b1-3/4)GlcNAc6S(b1-?)]GalNAc", return_matches = False) is True


def test_get_match_semantics():
    # Only maximal matches are reported, deterministically ordered by length then position
    assert get_match("[HexNAc]{2,}", "Gal(b1-4)GlcNAc(b1-4)GlcNAc(b1-4)GlcNAc") == ['GlcNAc(b1-4)GlcNAc(b1-4)GlcNAc']
    assert get_match("Hex-HexNAc", "Gal(b1-4)GlcNAc(b1-2)Man(a1-3)[Gal(b1-4)GlcNAc(b1-2)Man(a1-6)]Man(b1-4)GlcNAc(b1-4)GlcNAc") == [
        'Gal(b1-4)GlcNAc', 'Gal(b1-4)GlcNAc', 'Man(b1-4)GlcNAc']
    # % is topological: a terminal residue is not internal
    assert get_match("Hex%", "Neu5Ac(a2-3)Gal(b1-4)GlcNAc(b1-2)Man(a1-3)[Man(a1-6)]Man(b1-4)GlcNAc") == ['Gal', 'Man', 'Man']
    # lazy quantifiers honour their minimum
    assert get_match("Hex-[HexNAc]*?", "Gal(b1-4)GlcNAc(b1-4)GlcNAc") == ['Gal']
    assert get_match("Hex-[HexNAc]+?", "Gal(b1-4)GlcNAc(b1-4)GlcNAc") == ['Gal(b1-4)GlcNAc']
    # the boolean and the match list never disagree
    for pattern in ["Hex-HexNAc-([Hex|Fuc]){1,2}-HexNAc", ".-HexNAc$", "Hex%", "[HexNAc]{2,}"]:
        for glycan in ["Gal(b1-4)GlcNAc(b1-2)[GlcA(b1-3)Gal(b1-4)GlcNAc(b1-4)]Man(a1-3)[Gal(b1-4)GlcNAc(b1-2)Man(a1-6)]Man(b1-4)GlcNAc(b1-4)GlcNAc",
                       "Gal(b1-3)[Neu5Ac(a2-6)]GalNAc", "Man(a1-2)Man(a1-3)[Man(a1-6)]Man(b1-4)GlcNAc(b1-4)GlcNAc"]:
            assert bool(get_match(pattern, glycan)) == get_match(pattern, glycan, return_matches = False)
    # every returned match is a real substructure of the glycan
    glycan = "Neu5Ac(a2-3)Gal(b1-4)[Fuc(a1-3)]GlcNAc(b1-2)Man(a1-3)[Man(a1-6)]Man(b1-4)GlcNAc(b1-4)GlcNAc"
    assert all(subgraph_isomorphism(glycan, hit) for hit in get_match(".-.-([Hex|Fuc]){1,2}-.", glycan))


def test_apply_constraints_regex_context():
    bisected = ['GlcNAc(b1-2)Man(a1-3)[Man(a1-6)]Man(b1-4)GlcNAc(b1-4)GlcNAc',
                'GlcNAc(b1-2)Man(a1-3)[GlcNAc(b1-2)Man(a1-6)][GlcNAc(b1-4)]Man(b1-4)GlcNAc(b1-4)GlcNAc',
                'GlcNAc(b1-2)Man(a1-3)[GlcNAc(b1-2)Man(a1-6)][GlcNAc(b1-4)]Man(b1-4)GlcNAc(b1-4)[Fuc(a1-6)]GlcNAc']
    plain = construct_network(bisected, constraints = False)
    rule = {'product': 'GlcNAc(b1-2)Man(a1-6)', 'context': 'rGlcNAc(b1-2)-Man(a1-3)-([!GlcNAc(b1-4)])-Man(b1-4)', 'kind': 'requires',
            'glycan_class': 'N', 'enzyme': 'MGAT2', 'rationale': 'MGAT2 acts on the unbisected MGAT1 product', 'reference': 'test'}
    flagged = nx.get_edge_attributes(apply_constraints(plain.copy(), constraints = [rule], prune = False), 'constraint')
    # one glyco-regex says what the shipped table needs two rules for: no bisecting GlcNAc, and the MGAT1 product present
    pair = [set(nx.get_edge_attributes(apply_constraints(plain.copy(), constraints = [{**rule, **other}], prune = False), 'constraint'))
            for other in ({'context': 'GlcNAc(b1-4)Man(b1-4)GlcNAc', 'kind': 'forbids'}, {'context': 'GlcNAc(b1-2)Man(a1-3)'})]
    assert flagged and set(flagged) == pair[0] | pair[1] and pair[0] and pair[1]
    # an anchored context is something the IUPAC column cannot say at all
    anchored = nx.get_edge_attributes(apply_constraints(plain.copy(), prune = False, constraints = [
        {**rule, 'product': 'Fuc(a1-6)GlcNAc', 'context': 'r^GlcNAc(b1-2)-Man(a1-3)', 'enzyme': 'FUT8'}]), 'constraint')
    assert anchored and all('FUT8' in c for c in anchored.values())
    df = pd.DataFrame({'monolink': ['Gal(b1-4)', 'Gal(b1-4)'], 'glycoenzyme': ['B4GALT-terminal', 'B4GALT-bisecting'],
                       'glycoclass': ['B4GALT', 'B4GALT'], 'acceptor': ['r^GlcNAc(b1-2)-Man(a1-3)', 'GlcNAc(b1-4)Man(b1-4)']})
    assert monolink_to_glycoenzyme('Gal(b1-4)', df, mode = 'full', product = 'GlcNAc(b1-2)Man(a1-3)[Man(a1-6)]Man(b1-4)GlcNAc') == 'B4GALT-terminal'


def test_get_pvals_motifs_learn():
    cores = ["Gal(b1-4)Glc", "Gal(b1-4)GlcNAc", "Gal(b1-3)GlcNAc", "Gal(b1-3)GalNAc", "Gal(b1-4)GlcNAc(b1-3)Gal(b1-4)Glc",
             "Gal(b1-4)GlcNAc(b1-6)GalNAc", "Gal(b1-4)GlcNAc(b1-3)Gal(b1-4)GlcNAc", "Gal(b1-4)GlcNAc(b1-4)GlcNAc",
             "Gal(b1-4)GlcNAc(b1-2)Man(a1-3)[Man(a1-6)]Man(b1-4)GlcNAc(b1-4)GlcNAc", "Gal(b1-3)GlcNAc(b1-3)Gal(b1-4)Glc",
             "Gal(b1-4)GlcNAc(b1-6)Gal(b1-4)Glc", "Gal(b1-3)GalNAc(b1-4)Gal(b1-4)Glc",
             "Man(a1-3)[Man(a1-6)]Man(b1-4)GlcNAc(b1-4)GlcNAc", "GlcNAc(b1-2)Man(a1-3)[Man(a1-6)]Man(b1-4)GlcNAc(b1-4)GlcNAc",
             "Gal(b1-4)GlcNAc(b1-2)Man(a1-3)[Gal(b1-4)GlcNAc(b1-2)Man(a1-6)]Man(b1-4)GlcNAc(b1-4)GlcNAc",
             "Fuc(a1-2)Gal(b1-3)GlcNAc(b1-3)Gal(b1-4)Glc", "GalNAc(b1-4)GlcNAc", "GalNAc(b1-4)GlcNAc(b1-3)Gal(b1-4)Glc",
             "Gal(a1-3)Gal(b1-4)GlcNAc", "Gal(a1-3)[Fuc(a1-2)]Gal(b1-4)Glc", "Glc(b1-4)Glc", "Glc(b1-3)Glc(b1-3)Glc",
             "Man(a1-2)Man(a1-3)[Man(a1-6)]Man(b1-4)GlcNAc(b1-4)GlcNAc", "GlcNAc(b1-4)GlcNAc"]
    glycans = ["Neu5Ac(a2-6)" + c for c in cores] + ["Fuc(a1-2)" + c for c in cores]
    rng = np.random.default_rng(0)
    binding = np.array([3.0] * len(cores) + [0.0] * len(cores)) + rng.normal(0, 0.4, 2 * len(cores))
    out = get_pvals_motifs(pd.DataFrame({'glycan': glycans, 'binding': binding}), 'binding', learn = 2, feature_set = ['known'])
    learned = out['motif'].astype(str).str.startswith('r')
    # the planted signal comes back as a motif nobody listed, tested on the glycans the search never saw
    assert learned.any() and 'Neu5Ac' in out[learned]['motif'].iloc[0]
    assert out[learned]['effect_size'].max() > out[~learned]['effect_size'].max()
    with pytest.raises(ValueError):
        get_pvals_motifs(pd.DataFrame({'glycan': glycans[:20], 'binding': binding[:20]}), 'binding', learn = 2)
    # with one label column, a column that is no sample is no value: it is neither learned from nor z-scored
    assert get_pvals_motifs(pd.DataFrame({'glycan': glycans, 'binding': binding, 'note': 'x'}), 'binding', learn = 2, feature_set = ['known']).equals(out)


def test_learn_motifs_determinants():
    from glycowork.motif.annotate import _learn_motifs, _SearchSpace
    pool = [str(g) for g in glycan_binding.columns if str(g) not in ('target', 'protein')]
    sias = [g for g in pool if subgraph_isomorphism(g, 'Neu5Ac(a2-6)Gal')][:50]
    lexs = [g for g in pool if subgraph_isomorphism(g, 'Gal(b1-4)[Fuc(a1-3)]GlcNAc') and g not in sias][:50]
    plain = [g for g in pool if g not in sias and g not in lexs][:150]
    glycans = sias + lexs + plain
    sia = np.array([g in sias for g in glycans], dtype = float)
    lex = np.array([g in lexs for g in glycans], dtype = float)
    noise = np.random.default_rng(0).normal(0, 0.5, len(glycans))
    # one determinant gives one pattern, however many are asked for: the same thing written more or less fully is not a second one
    one, _ = _learn_motifs(glycans, 3 * sia + noise, top = 4)
    assert len(one) == 1 and 'Neu5Ac' in one[0]
    # two determinants give two
    two, _ = _learn_motifs(glycans, 3 * sia + 3 * lex + noise, top = 4)
    assert len(two) == 2 and any('Neu5Ac' in p for p in two) and any('Fuc' in p for p in two)
    # values that say nothing give none
    none, _ = _learn_motifs(glycans, noise, top = 4)
    assert not none
    # a glycan measured in several rows is one observation, so the half held back shares no glycan with the searched one
    rows = glycans * 3
    _, rest = _learn_motifs(rows, np.tile(3 * sia + noise, 3), top = 4)
    assert {rows[i] for i in rest}.isdisjoint({g for i, g in enumerate(rows) if i not in set(rest.tolist())})
    with pytest.raises(ValueError):
        _learn_motifs(['H5N4F1'] * 60, np.ones(60))  # compositions hold no motif to search
    # the prefilter reads a wildcard or an unplaced modification as the matcher does
    space = _SearchSpace(['Gal6S(b1-4)GlcNAc', 'GalOS(b1-4)GlcNAc', 'Gal(b1-4)GlcNAc', 'Man(a1-3)Man'])
    assert list(space.hits(((('GalOS', None, ()),), False, False))) == [True, True, False, False]
    assert space.hits(((('Monosaccharide', None, ()),), False, False)).all()


def test_motif_to_regex_hard_cases():
    # Branched motifs, several branches, non-anomeric linkages, slash linkages, stereo-prefixed residues, negated branches
    for motif in ["Gal(b1-4)[Fuc(a1-3)]GlcNAc", "Xyl(b1-2)[Man(a1-3)][Man(a1-6)]Man(b1-4)GlcNAc(b1-4)GlcNAc",
                  "Kdo(a2-4)Kdo(a2-6)GlcN(b1-6)GlcN", "Gal(b1-3/4)GlcNAc(b1-6)[Gal(b1-3)]GalNAc",
                  "D-IdoA(b1-3)GalNAc4S(b1-4)D-IdoA(b1-3)GalNAc4S", "Sia(a2-8)Sia(a2-8)Sia",
                  "Man(a1-3)[Man(a1-6)]Man(a1-6)[Man(a1-3)]Man(b1-4)GlcNAc",
                  "Neu5Ac(a2-3)Gal(b1-4)Glc-ol", "Rha(a1-3)Man(b1-2)Ery-ol", "3,6-Anhydro-Glc(?1-?)Glc(?1-?)Glc", "DDManHep(a1-3)Fuc(a1-3)2,5-Anhydro-Man",  # dashes inside a residue name
                  "Fuc(a1-11)Neu5Gc(a2-4)Neu5Ac"]:  # a two-digit acceptor position
        assert get_match(motif_to_regex(motif), motif, return_matches = False) is True
    # A branch that itself branches, and residues whose shorthand would stand for another anomeric carbon
    for motif in ["GlcNAc(b1-2)[GlcNAc(b1-4)]Man(a1-3)[GlcNAc(b1-2)[GlcNAc(b1-6)]Man(a1-6)]Man(b1-4)GlcNAc(b1-4)GlcNAc", "Fruf(a1-2)Fruf(b2-1)Fruf", "Rha(?1-?)Gal"]:
        assert get_match(motif_to_regex(motif), motif) == [canonicalize_iupac(motif)]


def test_get_match_agrees_with_subgraph_isomorphism():
    motifs = ["Gal(b1-4)[Fuc(a1-3)]GlcNAc", "Gal(b1-3)[GlcNAc(b1-6)]GalNAc", "Man(a1-3)[Man(a1-6)]Man(b1-4)GlcNAc(b1-4)GlcNAc",
              "Neu5Ac(a2-3)Gal(b1-4)GlcNAc", "Gal(b1-3)[!GlcNAc(b1-6)]GalNAc"]
    glycans = ["Gal(b1-4)[Fuc(a1-3)]GlcNAc(b1-2)Man(a1-3)[Gal(b1-4)GlcNAc(b1-2)Man(a1-6)]Man(b1-4)GlcNAc(b1-4)GlcNAc",
               "Neu5Ac(a2-3)Gal(b1-3)[GlcNAc(b1-6)]GalNAc", "Gal(b1-3)GalNAc", "Fuc(a1-2)Gal(b1-4)Glc-ol",
               "Man(a1-2)Man(a1-3)[Man(a1-6)]Man(b1-4)GlcNAc(b1-4)GlcNAc"]
    for motif in motifs:
        pattern = compile_pattern(motif_to_regex(motif))
        assert [bool(x) for x in get_match_batch(pattern, glycans, return_matches = False)] == [
            bool(subgraph_isomorphism(g, motif)) for g in glycans]


def test_digest_glycan():
    N = "Neu5Ac(a2-3)Gal(b1-4)GlcNAc(b1-2)Man(a1-3)[Gal(b1-4)[Fuc(a1-3)]GlcNAc(b1-2)Man(a1-6)]Man(b1-4)GlcNAc(b1-4)[Fuc(a1-6)]GlcNAc"
    assert digest_glycan(N, 'Sialidase A') == "Gal(b1-4)GlcNAc(b1-2)Man(a1-3)[Fuc(a1-3)[Gal(b1-4)]GlcNAc(b1-2)Man(a1-6)]Man(b1-4)GlcNAc(b1-4)[Fuc(a1-6)]GlcNAc"
    assert digest_glycan(N, 'ABS') == digest_glycan(N, ['Sialidase A'])  # abbreviations and names are the same enzyme
    # the whole panel, mannosidases included, walks a sialylated, core-fucosylated biantennary down to the core Man
    assert digest_glycan(N) == "Man(b1-4)GlcNAc(b1-4)GlcNAc"
    assert digest_glycan(N, ['Sialidase A', 'beta1-4 Galactosidase S', 'beta-N-Acetylglucosaminidase S', 'alpha1-3,4 Fucosidase']) == "Man(a1-3)[Man(a1-6)]Man(b1-4)GlcNAc(b1-4)[Fuc(a1-6)]GlcNAc"
    trace = digest_glycan(N, trace = True)
    assert list(trace.columns) == ['step', 'enzyme', 'released', 'product'] and trace['released'].iloc[0] == 'Neu5Ac'
    # the alpha1-3-fucosylated arm resists the galactosidase until the fucosidase has acted
    blocked = digest_glycan(N, ['Sialidase A', 'beta1-4 Galactosidase S'])
    assert 'Fuc(a1-3)[Gal(b1-4)]GlcNAc' in blocked and digest_glycan(blocked, ['alpha1-3,4 Fucosidase', 'beta1-4 Galactosidase S']).count('Gal') == 0
    assert digest_glycan("Gal(b1-4)GlcNAc", 'r^Gal(b1-4)') == 'GlcNAc'  # any glyco-regex is an enzyme
    with pytest.raises(ValueError):
        digest_glycan("Gal(b1-4)GlcNAc", 'Sialidase B')  # an enzyme that is in no table and spells no residue is not silently ignored
    assert digest_glycan("Gal(b1-4)Glc-ol", 'alpha1-2 Fucosidase') == "Gal(b1-4)Glc-ol"  # nothing to cut leaves the glycan alone
    assert len(get_exoglycosidases()) > 15 and 'pattern' in get_exoglycosidases().columns


def test_annotate_dataset_accepts_a_single_feature_name():
    assert len(annotate_dataset(['Gal(b1-4)Glc'], feature_set = 'known')) == 1
    # ...and a single custom motif string
    assert annotate_dataset(['Gal(b1-4)GlcNAc'], feature_set = ['custom'], custom_motifs = 'Gal(b1-4)GlcNAc')[
               'Gal(b1-4)GlcNAc'].iloc[0] == 1


def test_annotate_dataset_n_jobs(monkeypatch):
    main = sys.modules['__main__']
    monkeypatch.setattr('glycowork.motif.annotate._CHUNK_SIZE', 3)
    monkeypatch.setattr('glycowork.motif.annotate._MIN_PARALLEL', 1)
    monkeypatch.delenv('OPENBLAS_NUM_THREADS', raising = False)
    glycans = ["Neu5Ac(a2-3)Gal(b1-3)GalNAc", "Gal(b1-4)GlcNAc-ol", "Gal(b1-4)GlcNAc", "{Neu5Ac(a2-?)}Gal(b1-3)GalNAc", "Gal(b1-4)GlcNAc", "Fuc(a1-2)Gal(b1-3)GalNAc",
               "Man(a1-3)[Man(a1-6)]Man(b1-4)GlcNAc(b1-4)GlcNAc", "Rib5P-ol", "Gal(b1-4)[Fuc(a1-3)]GlcNAc(b1-3)Gal"]
    options = {'feature_set': ['size_branch', 'graph', 'custom', 'known'], 'custom_motifs': ['LacNAc_type2', 'r[Hex-HexNAc]{2,}']}
    # The last glycan has to be rescued, which rewrites the names of all of them
    for data in (glycans, [*glycans, "Ma3(Ma6)Mb4GNb4GN;"]):
        pd.testing.assert_frame_equal(annotate_dataset(data, n_jobs = 2, **options), annotate_dataset(data, **options), check_exact = True)
    assert 'OPENBLAS_NUM_THREADS' not in os.environ
    monkeypatch.setenv('OPENBLAS_NUM_THREADS', '7')
    pd.testing.assert_frame_equal(annotate_dataset(glycans, n_jobs = -1, condense = True), annotate_dataset(glycans, condense = True), check_exact = True)
    assert sys.modules['__main__'] is main and os.environ['OPENBLAS_NUM_THREADS'] == '7'
    # Seven distinct glycans and a floating one, which counts as 20, stay in one process below the threshold
    monkeypatch.setattr('glycowork.motif.annotate._MIN_PARALLEL', 28)
    monkeypatch.setattr('glycowork.motif.annotate._annotate_parallel', None)
    assert len(annotate_dataset(glycans, n_jobs = 2)) == len(glycans)
    monkeypatch.setattr('glycowork.motif.annotate._MIN_PARALLEL', 27)
    with pytest.raises(TypeError):
        annotate_dataset(glycans, n_jobs = 2)
    for bad in (0, -2):
        with pytest.raises(ValueError, match = 'n_jobs'):
            annotate_dataset(glycans, n_jobs = bad)


def test_annotate_chunk():
    from glycowork.motif.annotate import _annotate_chunk
    # What each worker of annotate_dataset(n_jobs = ...) runs, called in this process
    glycans, options = ["Gal(b1-4)GlcNAc", "Fuc(a1-2)Gal(b1-3)GalNAc"], {'feature_set': ['custom'], 'custom_motifs': ['rFoo-Hex', 'LacNAc_type2']}
    with pytest.warns(UserWarning, match = 'not known glycoletters'):
        expected = annotate_dataset(glycans, **options)
    # The calling process has already warned about the regex
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        pd.testing.assert_frame_equal(_annotate_chunk(glycans, **options), expected, check_exact = True)
    # A malformed glycan has to reach the calling process as an error, since only that one can rescue the whole dataset
    malformed = ["Ma3(Ma6)Mb4GNb4GN;"]
    assert len(annotate_dataset(malformed)) == 1
    with pytest.raises(Exception):  # annotate_dataset refuses it with a bare Exception
        _annotate_chunk(malformed)


def test_annotate_dataset_n_jobs_does_not_rerun_the_script(tmp_path):
    # Workers that ran the script again would load whatever it loads, and would fail without an if __name__ == '__main__' guard
    script = tmp_path / 'script.py'
    script.write_text("print('script runs')\n"
                      "from glycowork.motif import annotate\n"
                      "annotate._CHUNK_SIZE = annotate._MIN_PARALLEL = 1\n"
                      "print(annotate.annotate_dataset(['Gal(b1-4)GlcNAc', 'Gal(b1-3)GalNAc'], n_jobs = 2).shape[0])\n")
    result = subprocess.run([sys.executable, str(script)], capture_output = True, text = True, timeout = 120)
    assert result.stdout.split('\n')[:2] == ['script runs', '2'], result.stderr


def test_annotate_dataset_regex_motifs():
    glycans = ["Man(a1-2)Man(a1-3)[Man(a1-6)]Man(b1-4)GlcNAc(b1-4)GlcNAc",
               "GlcNAc(b1-2)Man(a1-3)[Man(a1-6)]Man(b1-4)GlcNAc(b1-4)GlcNAc",
               "Gal(b1-4)GlcNAc(b1-2)Man(a1-3)[Gal(b1-4)GlcNAc(b1-2)Man(a1-6)]Man(b1-4)GlcNAc(b1-4)GlcNAc",
               "Gal(b1-4)GlcNAc(b1-3)Gal(b1-4)GlcNAc(b1-3)Gal(b1-4)GlcNAc"]
    known = annotate_dataset(glycans, feature_set = ['known'])
    assert list(known['high_mannose']) == [1, 0, 0, 0]
    assert list(known['Nglycan_hybrid']) == [0, 1, 0, 0]
    assert list(known['Nglycan_complex']) == [0, 0, 1, 0]
    # r-prefixed custom motifs go through the same route and quantifiers count repeats
    custom = annotate_dataset(glycans, feature_set = ['custom'], custom_motifs = ['Gal(b1-4)GlcNAc', 'r[Hex-HexNAc]{2,}', 'high_mannose'])
    assert list(custom.columns) == ['Gal(b1-4)GlcNAc', 'r[Hex-HexNAc]{2,}', 'high_mannose']
    assert list(custom['Gal(b1-4)GlcNAc']) == [0, 0, 2, 3]
    assert list(custom['r[Hex-HexNAc]{2,}']) == [0, 0, 0, 1]
    assert list(custom['high_mannose']) == list(known['high_mannose'])
    # A named motif is counted with its termini spec, and a label that is neither a name nor a sequence is an error rather than a column of zeros
    assert annotate_dataset(['Gal(b1-4)GlcNAc(b1-3)Gal', 'Gal(b1-4)GlcNAc'], feature_set = 'custom', custom_motifs = 'Terminal_LacNAc_type2')['Terminal_LacNAc_type2'].tolist() == [1, 1]
    assert annotate_dataset(['Gal(b1-4)GlcNAc(b1-3)Gal'], feature_set = 'custom', custom_motifs = 'Internal_LacNAc_type2')['Internal_LacNAc_type2'].tolist() == [0]
    with pytest.raises(ValueError, match = 'neither motif_list names'):
        annotate_dataset(['Gal(b1-4)GlcNAc'], feature_set = 'custom', custom_motifs = 'H_type2')


def test_annotate_fixes():
    # Monosaccharides are counted per residue, so D-Fuc, LDManHep, and 6dTal do not also count as Fuc, Hep, and Tal
    counts = get_k_saccharides(['D-Fuc(a1-3)Gal(b1-4)Glc', 'LDManHep(a1-3)LDManHep(a1-5)Kdo', 'Rha(a1-2)6dTal', 'Hep(a1-3)Glc', 'Tal(a1-3)Glc'], up_to = True)
    assert counts.reindex(columns = ['Fuc', 'Hep', 'Tal'], fill_value = 0).values.tolist() == [[0, 0, 0], [0, 0, 0], [0, 0, 0], [0, 1, 0], [0, 0, 1]]
    # A size bin is labeled with exactly the sizes np.digitize puts in it, and there are never more bins than sizes in range
    sb = get_size_branching_features(['Glc', 'Gal(b1-4)Glc', 'Gal(b1-4)Gal(b1-4)Glc', 'Gal(b1-4)' * 5 + 'Glc', 'Gal(b1-4)' * 9 + 'Glc'])
    assert [c for c in sb.columns if c.startswith('Size')] == ['Size_1 - 3', 'Size_4 - 7', 'Size_8 - 10']
    assert sb.loc['Gal(b1-4)' * 5 + 'Glc', 'Size_4 - 7'] == 1
    assert list(get_size_branching_features(['Glc', 'Gal(b1-4)Glc']).columns) == ['Size_1', 'Size_2', 'Branch_0']
    # Repeats plus a glycan without a molecule no longer break the placeholder reindex, and an alditol keeps its two extra hydrogens
    glycans = ['Gal(b1-4)Glc', 'Gal(b1-4)Glc', 'Gal(b1-4)Glc-ol', 'Monosaccharide(?1-?)Glc']
    props = get_molecular_properties(glycans, placeholder = True)
    assert len(props) == 4 and not props.exact_mass.isna().any()
    chem = annotate_dataset(glycans[:3], feature_set = 'chemical')
    assert round(chem.exact_mass.iloc[2] - chem.exact_mass.iloc[0], 3) == 2.016
    # Sialic acids beyond Neu5Ac/Neu5Gc count as sialylated
    assert list(group_glycans_sia_fuc(['Kdn(a2-3)Gal(b1-4)Glc', 'Fuc(a1-2)Gal'], [0.1, 0.2])[0]) == ['Sia', 'Fuc']


def test_get_match_floating_parts():
    # A floating bit is numbered above the main chain, so the reducing end is not simply the highest node id
    assert get_match("GlcNAc$", "{Fuc(a1-3)}Gal(b1-4)GlcNAc") == get_match("GlcNAc$", "Gal(b1-4)GlcNAc")
    assert get_match("%Gal", "{Fuc(a1-3)}Gal(b1-4)GlcNAc(b1-3)Gal") == []
    assert get_match("%GlcNAc", "{Fuc(a1-3)}Gal(b1-4)GlcNAc(b1-3)Gal") == ['GlcNAc']


def test_get_matching_indices():
    # Test nested parentheses matching
    result = list(get_matching_indices("(a(b)c)", "(", ")"))
    assert len(result) == 2
    assert result[0][2] == 1  # Nested level
    assert result[1][2] == 0  # Outer level
    # Test square brackets
    result = list(get_matching_indices("[a[b]c]", "[", "]"))
    assert len(result) == 2
    assert result[0][2] == 1  # Nested level
    assert result[1][2] == 0  # Outer level
    # Test empty string
    result = list(get_matching_indices("", "(", ")"))
    assert len(result) == 0


def test_process_bonds_1():
    # Test basic linkages
    assert process_bonds(["a1-2"]) == ["α 2"]
    assert process_bonds(["b1-4"]) == ["β 4"]
    # Test uncertain linkages
    assert process_bonds(["?1-?"]) == ["?"]
    assert process_bonds(["b1-2"]) == ["β 2"]
    assert process_bonds(["a1-?"]) == ["α"]
    assert process_bonds(["x1-?"]) == ["-"]
    assert process_bonds(["1-3"]) == ["1 - 3"]
    assert process_bonds(["x1-3"]) == ["-"]
    # Test multiple bonds
    result = process_bonds([["a1-2", "b1-4"]])
    assert result == [["α 2", "β 4"]]


def test_draw_chem2d():
    missing_deps = []
    try:
        from rdkit.Chem import MolFromSmiles
        from rdkit.Chem.Draw import PrepareMolForDrawing
        from rdkit.Chem.Draw.rdMolDraw2D import MolDraw2DSVG
    except ImportError:
        missing_deps.append("RDKit")
    if missing_deps:
        pytest.skip(f"Required dependencies not installed: {', '.join(missing_deps)}")
    # Test basic 2D drawing
    result = draw_chem2d("GlcNAc(b1-4)GlcA", ["GlcNAc"])
    # Test with filepath
    draw_chem2d("GlcNAc(b1-4)GlcA", ["GlcNAc"], filepath="test.svg")
    assert Path("test.svg").exists()
    draw_chem2d("GlcNAc(b1-4)GlcA", ["GlcNAc"], filepath="test.pdf")
    assert Path("test.pdf").exists()
    # Test with unsupported glycan
    with patch('glycowork.motif.processing.IUPAC_to_SMILES', side_effect=Exception), pytest.raises(Exception):
        draw_chem2d("InvalidGlycan", ["GlcNAc"])
    with pytest.raises(ValueError, match = r"No highlight color for \['Foo'\]"):  # every highlighted monosaccharide needs its SNFG hue
        draw_chem2d("GlcNAc(b1-4)GlcA", "Foo")


def test_draw_chem2d_file_formats(tmp_path):
    pytest.importorskip("rdkit")
    draw_chem2d("GlcNAc(b1-4)GlcA", ["GlcNAc"], filepath = tmp_path / "chem.png")
    assert (tmp_path / "chem.png").read_bytes()[:8] == b'\x89PNG\r\n\x1a\n'
    # Anything but .svg, .pdf, or .png is refused, and nothing is written
    with pytest.raises(ValueError, match = r"\.svg, \.pdf, or \.png"):
        draw_chem2d("GlcNAc(b1-4)GlcA", ["GlcNAc"], filepath = tmp_path / "chem.jpg")
    assert not (tmp_path / "chem.jpg").exists()


def test_pdb_to_iupac_glycam_codes():
    from glycowork.motif.processing import PDB_TO_IUPAC
    # GLYCAM's third letter is the anomer and ring: A/D alpha, B/U beta
    assert PDB_TO_IUPAC['WOA'] == 'GalA(a' and PDB_TO_IUPAC['ZaD'] == 'Araf(a' and PDB_TO_IUPAC['5AU'] == 'D-Araf(b'
    assert PDB_TO_IUPAC['8SB'] == PDB_TO_IUPAC['0SB'] == 'Neu5Ac(b' and PDB_TO_IUPAC['0CD'] == 'Fruf(a'


def test_draw_chem3d():
    missing_deps = []
    try:
        from rdkit.Chem import MolFromSmiles, AddHs, RemoveHs, MolToPDBFile
        from rdkit.Chem.AllChem import EmbedMolecule, MMFFOptimizeMolecule
    except ImportError:
        missing_deps.append("RDKit")
    if missing_deps:
        pytest.skip(f"Required dependencies not installed: {', '.join(missing_deps)}")
    # Test basic 3D drawing
    draw_chem3d("GlcNAc(b1-4)[Fuc(a1-6)]GlcNAc", ["GlcNAc"])
    with pytest.raises(ValueError, match = r"No highlight color for \['Foo'\]"):
        draw_chem3d("GlcNAc(b1-4)[Fuc(a1-6)]GlcNAc", ["GlcNAc", "Foo"])
    # Test with filepath
    draw_chem3d("GlcNAc(b1-4)[Fuc(a1-6)]GlcNAc", ["GlcNAc"], filepath="test.pdb")
    # Test with non-PDB filepath
    with patch('builtins.print') as mock_print:
        draw_chem3d("GlcNAc(b1-4)[Fuc(a1-6)]GlcNAc", ["GlcNAc"], filepath = "test.svg")
    # Test RDKit fallback with glycan not on GlycoShape
    draw_chem3d("Fuc(a1-2)Gal6S(b1-3)[Fuc(a1-4)]GlcNAc6S", ["Fuc"])
    # Test reading an existing conformer back in instead of embedding one
    draw_chem3d("GlcNAc(b1-4)[Fuc(a1-6)]GlcNAc", ["GlcNAc"], pdb_file = "test.pdb")
    GlycoDraw("GlcNAc(b1-4)[Fuc(a1-6)]GlcNAc", draw_method = 'chem3d')


def test_glycodraw():
    # Test basic drawing
    result = GlycoDraw("GlcNAc(b1-4)GlcA", suppress=True)
    assert result is not None
    result = GlycoDraw("{Gal(b1-4)}GlcNAc(b1-4)GlcA", suppress=True)
    assert result is not None
    result = GlycoDraw("Gal(b1-4)GlcNAc(b1-2)Man(a1-3)[Gal(b1-4)GlcNAc(b1-2)Man(a1-6)][Xyl(b1-2)]Man(b1-4)GlcNAc(b1-4)[Fuc(a1-3)]GlcNAc", suppress=True)
    assert result is not None
    result = GlycoDraw("Terminal_Fuc(a1-2)Gal", suppress=True)
    assert result is not None
    result = GlycoDraw("Neu5Ac(a2-?)Gal(b1-4)GlcNAc(b1-2)Man(a1-3)[Fuc(a1-3)[Gal(b1-4)]GlcNAc(b1-2)Man(a1-6)][Xyl(b1-2)][GlcNAc(b1-4)]Man(b1-4)GlcNAc(b1-4)[Fuc(a1-6)]GlcNAc", suppress=True)
    assert result is not None
    result = GlycoDraw("Neu5Ac(a2-3)[GalNAc(b1-4)]Gal(b1-4)[Fuc(a1-3)]GlcNAc(b1-2)[Neu5Ac(a2-3)Gal(b1-4)GlcNAc(b1-4)]Man(a1-3)[Fuc(a1-2)Gal(b1-4)[Fuc(a1-3)]GlcNAc(b1-2)[Gal(b1-4)GlcNAc(b1-6)]Man(a1-6)][Xyl(b1-2)]Man(b1-4)GlcNAc(b1-4)[Fuc(a1-3)][Fuc(a1-6)]GlcNAc", suppress=True)
    assert result is not None
    result = GlycoDraw("Fuc(a1-3)[Gal(b1-4)]GlcNAc(b1-2)[Fuc(a1-3)[Gal(b1-4)]GlcNAc(b1-?)]Man(a1-?)[Fuc(a1-3)[Gal(b1-4)]GlcNAc(b1-2)[Fuc(a1-3)[Gal(b1-4)]GlcNAc(b1-?)]Man(a1-?)][GlcNAc(b1-4)]Man(b1-4)GlcNAc(b1-4)[Fuc(a1-6)]GlcNAc", suppress=True)
    assert result is not None
    result = GlycoDraw("{Neu5Ac(a2-3)}{Neu5Ac(a2-6)}Gal", suppress=True)
    assert result is not None
    result = GlycoDraw("H5N3F1", suppress = True)
    assert result is not None
    # a composition's dHex, written F or Fuc, gets Fuc's red triangle
    assert col_dict_base['snfg_red'] in result.as_svg() and col_dict_base['snfg_red'] in GlycoDraw("H5N3Fuc1", suppress = True).as_svg()
    # Test vertical orientation
    result = GlycoDraw("GlcNAc(b1-4)GlcA", vertical=True, suppress=True)
    assert result is not None
    # Test compact mode
    result = GlycoDraw("GlcNAc(b1-4)GlcA", compact=True, suppress=True)
    assert result is not None
    # Test with highlighting
    result = GlycoDraw("GlcNAc(b1-4)GlcA", highlight_motif="GlcNAc", suppress=True)
    assert result is not None
    result = GlycoDraw("GlcNAc(b1-4)GlcA", per_residue=[0.8, 0.2], suppress=True)
    assert result is not None
    result = GlycoDraw("Neu5Ac(a2-3)Gal(b1-4)GlcNAc(b1-6)[Neu5Ac(a2-3)Gal(b1-3)]GalNAc", highlight_motif="r[Sia]{,1}-[.]{,1}-([dHex]){,1}-.b3(?=-GalNAc)", suppress=True)
    assert result is not None
    result = GlycoDraw("GlcNAc(b1-2)Man(a1-3)[GlcNAc(b1-2)Man(a1-6)][Xyl(b1-2)]Man(b1-4)GlcNAc(b1-4)GlcNAc", highlight_motif="Xyl(b1-2)Man", reverse_highlight=True, suppress=True)
    assert result is not None
    result = GlycoDraw("Neu5Ac(a2-3)Gal(b1-4)[Fuc(a1-3)]GlcNAc(b1-6)[Neu5Ac(a2-3)Gal(b1-3)]GalNAc", highlight_motif="iNtErNaLlEwIsX", suppress=True)
    assert result is not None
    result = GlycoDraw("Neu5Ac(a2-3)Gal(b1-4)[Fuc(a1-3)]GlcNAc(b1-6)[Neu5Ac(a2-3)Gal(b1-3)]GalNAc",
                       highlight_motif = "LewisX", suppress = True)
    assert result is not None
    result = GlycoDraw("Neu5Ac(a2-3)Gal(b1-4)GlcNAc(b1-6)[Neu5Ac(a2-3)Gal(b1-3)]GalNAc", highlight_linkages=[0, 3], suppress=True)
    assert result is not None
    result = GlycoDraw("Neu5Ac(a2-3)Gal(b1-4)[Fuc(a1-3)]GlcNAc(b1-6)[Neu5Ac(a2-3)Gal(b1-3)]GalNAc", reducing_end_label = "Mucin", suppress=True)
    assert result is not None
    result = GlycoDraw("Gal(b1-3)[!GlcNAc(b1-6)]GalNAc", suppress=True)
    assert result is not None
    result = GlycoDraw("Gal(b1-4)", show_linkage=True, per_residue=[0.9], suppress=True)
    assert result is not None
    # Test with repeat unit
    result = GlycoDraw("GlcNAc(b1-4)GlcA(b1-3)", repeat=True, suppress=True)
    assert result is not None
    result = GlycoDraw("GlcNAc(b1-4)GlcA(b1-3)", repeat=3, suppress=True)
    assert result is not None
    result = GlycoDraw("GlcNAc(b1-4)GlcA(b1-3)", repeat='2-3', suppress=True)
    assert result is not None
    result = GlycoDraw("Gal(b1-4)GlcNAc(b1-3)Gal(b1-4)GlcNAc", repeat=True, repeat_range=[1,2], suppress=True)
    assert result is not None
    # Test chemical drawing modes
    result = GlycoDraw("Neu5Ac(a2-3)Gal(b1-4)GlcNAc(b1-6)[Neu5Ac(a2-3)Gal(b1-3)]GalNAc", draw_method="chem2d", suppress=True)
    # Test name recognition
    result = GlycoDraw("Terminal_LewisX", suppress=True)
    assert result is not None
    result = GlycoDraw("DManpa1-3[DManpa1-6][DXylpb1-2]DManpb1-4DGlcpNAcb1-4[LFucpa1-3]DGlcpNAca1-OH", suppress=True)
    assert result is not None
    result = GlycoDraw("Internal_LewisA", restrict_vocab=True, suppress=True)
    assert result is not None
    result = GlycoDraw("oglycan-core1", suppress=True)
    assert result is not None
    # Test narrow monosaccharide wildcards
    result = GlycoDraw("GalNAc/GlcNAc(?1-3/4)Gal/Glc(b1-3)GalNAc", suppress = True)
    assert result is not None
    result = GlycoDraw("Fuc/Rha(a1-2)Gal(b1-3)GalNAc", suppress = True)
    assert result is not None
    result = GlycoDraw("Neu5Ac/Neu5Gc(a2-3)Gal(b1-3)GalNAc", suppress = True)
    assert result is not None
    result = GlycoDraw('HexNAc(b1-4)Hex', per_residue = [0.2, 0.8], suppress = True)
    assert result is not None
    # Test file saving
    GlycoDraw("GlcNAc(b1-4)GlcA", filepath="test.svg")
    assert Path("test.svg").exists()
    GlycoDraw("GlcNAc(b1-4)GlcA", filepath="test.pdf")
    assert Path("test.pdf").exists()
    GlycoDraw("GlcNAc(b1-4)GlcA", filepath="test.png")
    assert Path("test.png").exists()
    # Die-cut sticker: the cut border widens the canvas and reaches every backend
    assert GlycoDraw("GlcNAc(b1-4)GlcA", sticker = True, suppress = True).drawing_obj.width > \
           GlycoDraw("GlcNAc(b1-4)GlcA", suppress = True).drawing_obj.width
    GlycoDraw("GlcNAc(b1-4)GlcA", filepath = "test.svg", sticker = True)
    cut_svg = Path("test.svg").read_text(encoding = "utf-8")
    assert 'feDropShadow' in cut_svg and 'aria-label=' in cut_svg  # glycorender route, alt text kept
    from xml.dom.minidom import parseString
    parseString(cut_svg.encode('utf-8'))  # well-formed: an attribute named twice on the root made every browser refuse it
    parseString(GlycoDraw("GlcNAc(b1-4)GlcA", shadow = True, suppress = True).as_standalone_svg().encode('utf-8'))
    GlycoDraw("GlcNAc(b1-4)GlcA", filepath = "test.pdf", sticker = True)
    assert Path("test.pdf").exists()
    GlycoDraw("GlcNAc(b1-4)GlcA", filepath = "test.png", sticker = {'edge': 1.5})
    assert Path("test.png").exists()
    # Inline Markdown: the standalone SVG as a data URI, sized per symbol so glycans of any size share one symbol height
    md = GlycoDraw("GlcNAc(b1-4)GlcA", sticker = True, suppress = True).as_markdown()
    assert md.startswith('<img src="data:image/svg+xml;base64,') and 'alt="SNFG diagram of GlcNAc(b1-4)GlcA' in md
    assert 'feDropShadow' in base64.b64decode(md.split('base64,')[1].split('"')[0]).decode('utf-8')
    assert [re.search(r'height="(\d+)" style="height: \1px;', GlycoDraw(g, dim = dim, suppress = True).as_markdown(size = size)).group(1)
            for g, dim, size in [("GlcNAc(b1-4)GlcA", 50, 16), ("GlcNAc(b1-4)GlcA", 100, 16), ("GlcNAc(b1-4)GlcA", 50, 32),
                                 (["GlcNAc(b1-4)GlcA", "Gal(b1-3)GalNAc"], 50, 16)]] == ['23', '23', '45', '23']
    # Test invalid glycan
    with pytest.raises(Exception):
        GlycoDraw("InvalidGlycan", restrict_vocab = True)
    with pytest.raises(ValueError):
        GlycoDraw("GlcNAc(b1-4)GlcA", filepath = "test.jpg")
    # A repeat unit pads per_residue on both ends, and a floaty bit outside the vocabulary is drawn as text
    result = GlycoDraw("Gal(b1-4)GlcNAc(b1-3)", repeat = True, per_residue = [0.2, 0.5], suppress = True)
    assert result is not None
    result = GlycoDraw("{Xyzzy(b1-?)}Gal(b1-4)GlcNAc", suppress = True)
    assert result is not None
    result = GlycoDraw("Gal(b1-4)[Fuc(a1-3)]GlcNAc(b1-3)Gal", repeat = True, compact = True, suppress = True)
    assert result is not None


def test_glycodraw_compositions_and_lists():
    # A composition dict, as glycan_to_composition returns it, goes through canonicalize_composition and draws exactly
    # like its canonical string; a spelled-out Sulfate is the canonical S
    assert canonicalize_composition({'Hex': 5, 'HexNAc': 4, 'Sulfate': 1, 'dHex': 0}) == {'Hex': 5, 'HexNAc': 4, 'S': 1}
    lacnac = glycan_to_composition("Neu5Ac(a2-3)Gal6S(b1-4)GlcNAc")
    assert canonicalize_composition(lacnac, as_string = True) == "H1N1A1S1"
    comp = GlycoDraw({'Hex': 5, 'HexNAc': 4, 'Sulfate': 1}, suppress = True)
    assert comp.as_svg() == GlycoDraw("H5N4S1", suppress = True).as_svg()
    assert comp.alt_text == "SNFG composition diagram of H5N4S1: 5 Hex, 4 HexNAc, 1 S."
    # A residue without an SNFG symbol is spelled out, and its count follows it instead of running into the name
    comp = GlycoDraw({'Hex': 5, 'HexNAc': 4, 'HexNAz': 1}, suppress = True)
    assert comp.as_svg() == GlycoDraw("H5N4HexNAz1", suppress = True).as_svg()
    boxes = {el.escaped_text: _drawn_extent(el, [])[0] for el in comp.drawing_obj.elements[0].children
             if isinstance(el, draw.Text) and el.escaped_text}
    assert boxes['HexNAz'][2] < boxes['1'][0]
    # A list is drawn as one grid, compositions included
    grid = GlycoDraw(["Gal(b1-4)GlcNAc", {'Hex': 3, 'HexNAc': 2}], vertical = True, suppress = True)
    assert grid.vertical and grid.alt_text == "SNFG diagrams of 2 glycans: Gal(b1-4)GlcNAc; H3N2."
    # a sialic acid of known linkage, from a linkage-specific derivatization, is its symbol with the linkage after its count
    texts = [el.escaped_text for el in GlycoDraw('H5N4E1L1', suppress = True).drawing_obj.elements[0].children if isinstance(el, draw.Text)]
    assert '1 α2,6' in texts and '1 α2,3' in texts


def test_glycodraw_floating_bits_keep_their_branches():
    # Every residue of a branched floating bit gets its symbol and every linkage its bond
    for glycan, n in (("{Gal(b1-4)[Fuc(a1-3)]GlcNAc(b1-?)}Gal(b1-4)GlcNAc", 5),
                      ("{Gal(b1-3)[Neu5Ac(a2-6)]GlcNAc(b1-3)[Gal(b1-4)]GlcNAc(b1-?)}Gal(b1-4)Glc", 7)):
        svg = GlycoDraw(glycan, suppress = True).as_svg()
        assert svg.count('snfg-symbol') == n and svg.count('snfg-linkage') == n - 1


def test_glycodraw_vertical_free_text_stays_upright():
    flat, turned = (GlycoDraw("GlcNAc(b1-4)GlcA(b1-3)", repeat = 3, vertical = v, suppress = True).drawing_obj
                    .elements[0].children[-1] for v in (False, True))
    (bx0, by0, bx1, by1), = _drawn_extent(flat, [])
    # The repeat count turns back upright about its middle, against the quarter turn of the whole drawing...
    assert flat.escaped_text == 'n = 3'
    assert turned.args['transform'] == f'rotate(-90 {(bx0 + bx1) / 2} {(by0 + by1) / 2})'
    # ...and still starts right below the chain, so that it grows away from it instead of into it
    (tx0, ty0, tx1, ty1), = _drawn_extent(turned, [])
    assert ty0 == pytest.approx(by0) and ty1 - ty0 == pytest.approx(bx1 - bx0)
    # A reducing-end label starts just past the end of its bond, however wide its letters, also in compact mode, and in vertical mode it turns about its middle to start there too
    for kwargs in ({}, {'compact': True}, {'vertical': True}, {'vertical': True, 'compact': True}):
        bond, label = GlycoDraw("Gal(b1-4)GlcNAc", reducing_end_label = "OMe", suppress = True, **kwargs).drawing_obj.elements[0].children[:2]
        (_x0, _y0, end, _y1), (lx0, ly0, _lx1, ly1) = _drawn_extent(bond, []) + _drawn_extent(label, [])
        assert end < lx0 < end + 6 and ly0 < 0 < ly1
    turned = GlycoDraw("Gal(b1-4)GlcNAc", reducing_end_label = "Mucin", vertical = True, suppress = True).drawing_obj.elements[0].children[1]
    (bx0, by0, bx1, by1), = _drawn_extent(turned.children[0], [])
    assert turned.args['transform'] == f'rotate(-90 {(bx0 + bx1) / 2} {(by0 + by1) / 2})'


def test_glycodraw_repeat_range_brackets_clear_the_linkage_labels():
    d = GlycoDraw("Gal(b1-4)GlcNAc(b1-3)Gal(b1-4)GlcNAc", repeat = True, repeat_range = [1, 2], suppress = True)
    children = d.drawing_obj.elements[0].children
    brackets = [b for el in children if str(el.args.get('transform', '')).startswith('rotate(')
                for b in _drawn_extent(el, [])]
    labels = [b for el in children if isinstance(el, draw.Text) and el.args.get('x') is None
              for b in _drawn_extent(el, [])]
    assert len(brackets) == 2 and len(labels) == 3
    # Each bracket stands between a symbol and the linkage label beside it, not through the label
    assert not any(a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3] for a in brackets for b in labels)


def test_glycodraw_branch_spacing():
    # Verify that heavily branched glycans keep long antennas separated vertically
    glycan = canonicalize_iupac("FA3F2G3S[3,6,6]3")
    data = get_coordinates_and_labels(glycan, highlight_motif=None,
                                      termini_list=[], reverse_highlight=False)
    l1_sugars, l1_y_pos = data[1][0], data[1][2]
    # Extract y positions for branches that contain multiple residues (long arms)
    long_branch_starts = sorted(ys[0] for sugars, ys in zip(l1_sugars, l1_y_pos) if len(sugars) > 1)
    # Need at least two long arms to check spacing
    assert len(long_branch_starts) >= 2
    # Require a full symbol height (>=1.0) between each long arm so they do not overlap
    assert all(abs(b - a) >= 1.0 for a, b in zip(long_branch_starts, long_branch_starts[1:]))


@pytest.mark.parametrize("glycan", GLYCAN_TEST_CASES)
def test_glycodraw_complex(glycan):
    result = GlycoDraw(glycan, suppress=True)
    assert result is not None


def test_plot_glycans_excel(tmp_path):
    # Create test directory
    test_dir = tmp_path / "test_folder"
    test_dir.mkdir()
    # Create test DataFrame
    df = pd.DataFrame({
        'Glycans': ['GlcNAc(b1-4)GlcA', 'Man(a1-3)Man'],
        'Values': [1, 2]
    })
    # Make sure PIL.Image are available
    from PIL import Image
    # Run the actual function to plot glycans and save to Excel
    plot_glycans_excel(df, str(test_dir))
    # Assert that the output file exists
    output_file = test_dir / "output.xlsx"
    assert output_file.exists(), f"Expected output file {output_file} to be created."
    # Load the output Excel file and check if image was inserted
    from openpyxl import load_workbook
    # Load workbook
    wb = load_workbook(output_file)
    sheet = wb.active
    # Check if the image is inserted by checking for a non-empty cell
    # This assumes the image is inserted in the third column and second row
    cell = sheet.cell(row=2, column=3)
    assert cell.value is None, "Expected an image to be inserted into the Excel sheet."
    assert all(c.font.b and c.border.bottom.style == 'thin' and c.alignment.horizontal == 'center' for c in sheet[1])  # the header row as pandas 2 styled it, on pandas 3 too
    # Test with different scaling
    plot_glycans_excel(df, str(test_dir), scaling_factor=0.5)
    # Test with compact mode
    plot_glycans_excel(df, str(test_dir), compact=True)
    # Test with CSV input
    csv_path = test_dir / "test.csv"
    df.to_csv(csv_path, index = False)
    plot_glycans_excel(str(csv_path), str(test_dir))
    # Test with Excel input
    excel_path = test_dir / "test.xlsx"
    df.to_excel(excel_path, index = False)
    plot_glycans_excel(str(excel_path), str(test_dir))
    # Test with different glycan column
    df2 = pd.DataFrame({
            'Other': ['GlcNAc(b1-4)GlcA', 'Man(a1-3)Man'],
            'Values': [1, 2]
    })
    plot_glycans_excel(df2, str(test_dir), glycan_col_num = 0)
    # An .xlsx path names the workbook itself, while any other file suffix is a mistake
    plot_glycans_excel(df, str(test_dir / "out.xlsx"))
    assert (test_dir / "out.xlsx").exists()
    with pytest.raises(ValueError):
        plot_glycans_excel(df, str(test_dir / "out.csv"))
    # An existing folder whose name contains a dot is still a folder
    (tmp_path / "run.v2").mkdir()
    plot_glycans_excel(df, str(tmp_path / "run.v2"))
    assert (tmp_path / "run.v2" / "output.xlsx").exists()
    # A cell holding a list of glycans is drawn from its first entry
    plot_glycans_excel(pd.DataFrame({'Glycans': [['GlcNAc(b1-4)GlcA']], 'Values': [1]}), str(tmp_path / "listcell"))
    # ...and one that cannot be drawn names its row
    with pytest.raises(ValueError):
        plot_glycans_excel(pd.DataFrame({'Glycans': ['NotAGlycan'], 'Values': [1]}), str(tmp_path / "undrawable"))
    assert not (tmp_path / "undrawable" / "output.xlsx").exists()  # closed and removed, not left open and half-written
    # A bare column or list of glycans becomes a one-column sheet next to its drawings
    plot_glycans_excel(df['Glycans'], str(tmp_path / "series.xlsx"))
    assert [c.value for c in load_workbook(tmp_path / "series.xlsx").active[1]] == ['Glycans', 'SNFG']
    plot_glycans_excel(['GlcNAc(b1-4)GlcA'], str(tmp_path / "list.xlsx"))
    assert [c.value for c in load_workbook(tmp_path / "list.xlsx").active[1]] == ['glycan', 'SNFG']
    # Clean up the test folder after the test
    shutil.rmtree(test_dir)


def test_draw_glycans_in_sheet(tmp_path):
    # Glycans drawn into a sheet that is not the workbook's first, among other sheets: one scale for every glycan, compositions drawn too, an empty cell left
    # empty, and add_svg_twins gives each picture its SVG on whichever drawing part it sits
    import struct
    import zipfile
    from openpyxl import Workbook
    wb = Workbook()
    wb.active.title = 'About'
    sheet = wb.create_sheet('Glycans')
    glycans = ['Gal(b1-3)GalNAc', None, {'Hex': 5, 'HexNAc': 4}, 'Neu5Ac(a2-3)Gal(b1-3)[Gal(b1-4)GlcNAc(b1-6)]GalNAc']
    svgs = draw_glycans_in_sheet(sheet, glycans, 2)
    assert len(sheet._images) == 3 and len(svgs) == 3
    # (shown at a quarter of the PNG, to the nearest pixel)
    scales = {round(img.width / struct.unpack('>II', img._data()[16:24])[0], 2) for img in sheet._images}
    assert scales == {0.25}
    path = tmp_path / 'two_sheets.xlsx'
    wb.save(path)
    add_svg_twins(path, svgs)
    with zipfile.ZipFile(path) as z:
        names = z.namelist()
        assert sum(n.endswith('.svg') for n in names) == 3 and b'svgBlip' in z.read('xl/drawings/drawing1.xml')
    with pytest.raises(ValueError):
        draw_glycans_in_sheet(Workbook().active, ['NotAGlycan(b1-4)Glc'], 1)


def test_plot_glycans_excel_column_name_and_kwargs(tmp_path):
    from openpyxl import load_workbook
    df = pd.DataFrame({'Values': [1], 'Glycan': ['GlcNAc(b1-4)GlcA']})
    # The glycan column can be named, and GlycoDraw options such as vertical reach every drawing
    plot_glycans_excel(df, str(tmp_path / "flat.xlsx"), glycan_col_num = 'Glycan')
    plot_glycans_excel(df, str(tmp_path / "tall.xlsx"), glycan_col_num = 'Glycan', vertical = True)
    flat, tall = (load_workbook(tmp_path / name).active for name in ("flat.xlsx", "tall.xlsx"))
    assert len(flat._images) == len(tall._images) == 1
    assert tall.row_dimensions[2].height > flat.row_dimensions[2].height
    assert tall.column_dimensions['C'].width < flat.column_dimensions['C'].width
    # Each picture carries a vector twin that Excel 2016+ draws, and its PNG fallback is 4x the display size
    import zipfile
    with zipfile.ZipFile(tmp_path / "flat.xlsx") as z:
        names = ('drawings/drawing1.xml', 'media/image1.png', 'media/image1.svg', 'drawings/_rels/drawing1.xml.rels')
        drawing, png, svg, rels = (z.read('xl/' + name) for name in names)
        assert b'image/svg+xml' in z.read('[Content_Types].xml') and b'image1.svg" Id="rId1s"' in rels
    assert b'<asvg:svgBlip' in drawing and b'r:embed="rId1s"' in drawing
    assert svg.startswith(b'<?xml') and b'<text' not in svg
    display_width = int(re.search(rb'<ext cx="(\d+)"', drawing).group(1)) / 9525
    assert abs(int.from_bytes(png[16:20], 'big') - 4 * display_width) <= 2
    # The column fits the widest picture, not whichever came last
    big = 'Neu5Ac(a2-3)Gal(b1-4)GlcNAc(b1-2)Man(a1-3)[Gal(b1-4)GlcNAc(b1-2)Man(a1-6)]Man(b1-4)GlcNAc'
    plot_glycans_excel(pd.DataFrame({'Glycan': [big, 'Gal(b1-3)GalNAc']}), str(tmp_path / "two.xlsx"))
    with zipfile.ZipFile(tmp_path / "two.xlsx") as z:
        widest = int(re.search(rb'<ext cx="(\d+)"', z.read('xl/drawings/drawing1.xml')).group(1)) / 9525
    assert round(load_workbook(tmp_path / "two.xlsx").active.column_dimensions['B'].width * 7) >= widest
    # Office's SVG renderer ignores filters, so shadowed glycans keep only their PNG, while a sticker cut is vector
    plot_glycans_excel(df, str(tmp_path / "shadow.xlsx"), glycan_col_num = 'Glycan', shadow = True)
    plot_glycans_excel(df, str(tmp_path / "sticker.xlsx"), glycan_col_num = 'Glycan', sticker = True)
    with zipfile.ZipFile(tmp_path / "shadow.xlsx") as shadow, zipfile.ZipFile(tmp_path / "sticker.xlsx") as sticker:
        assert 'xl/media/image1.svg' not in shadow.namelist() and 'xl/media/image1.svg' in sticker.namelist()
    # Without a drawable glycan there is nothing to patch
    plot_glycans_excel(pd.DataFrame({'Glycan': [np.nan]}), str(tmp_path / "none.xlsx"))
    assert not load_workbook(tmp_path / "none.xlsx").active._images
    # Motif-level results hold motifs defined by a glyco-regex, which match a family of structures: their cells stay empty while named motifs are drawn
    plot_glycans_excel(pd.DataFrame({'Glycan': ['LewisX', 'Nglycan_complex', 'Gal(b1-4)GlcNAc']}), str(tmp_path / "motifs.xlsx"))
    assert [image.anchor._from.row for image in load_workbook(tmp_path / "motifs.xlsx").active._images] == [1, 3]
    with pytest.raises(ValueError, match = 'Could not draw'):
        plot_glycans_excel(pd.DataFrame({'Glycan': ['Gal(b1-4)GlcNAcc']}), str(tmp_path / "typo.xlsx"))


def test_plot_glycans_grid(tmp_path):
    glycans = ["Gal(b1-4)GlcNAc", "Neu5Ac(a2-3)Gal(b1-4)GlcNAc", "Fuc(a1-2)Gal", "Man(a1-3)[Man(a1-6)]Man", "H5N4"]
    # A filtered Series keeps its index (1 to 5 here), so captions have to be taken by position
    labels = pd.Series(['dropped', 'a', 'b', 'c', 'd', 'e'])[1:]
    grid = plot_glycans_grid(pd.Series(glycans), ncols = 2, labels = labels, suppress = True)
    caps = {el.escaped_text: (el.args['x'], el.args['y']) for el in grid.drawing_obj.elements
            if isinstance(el, draw.Text)}
    assert list(caps) == ['a', 'b', 'c', 'd', 'e']
    # Two per row, each caption centered under its own column
    assert caps['a'][0] == caps['c'][0] == caps['e'][0] < caps['b'][0] == caps['d'][0]
    assert caps['a'][1] == caps['b'][1] < caps['c'][1] == caps['d'][1] < caps['e'][1]
    assert grid.alt_text == "SNFG diagrams of 5 glycans: " + "; ".join(glycans) + "."
    assert [el.escaped_text for el in plot_glycans_grid(glycans[0], labels = "LacNAc", suppress = True).drawing_obj
    .elements if isinstance(el, draw.Text)] == ['LacNAc']
    with pytest.raises(ValueError, match = "labels has 1 entries"):
        plot_glycans_grid(glycans, labels = ['only one'])
    # Vertical glycans stand on their reducing end, so every one in a row ends at the same height, above its caption
    tall = plot_glycans_grid(glycans[:3], labels = ['x', 'y', 'z'], vertical = True,
                             filepath = tmp_path / "grid.svg")
    assert tall.vertical and (tmp_path / "grid.svg").exists()
    shifts = [float(el.args['transform'].split()[1][:-1]) for el in tall.drawing_obj.elements
              if isinstance(el, draw.Group)]
    boxes = [GlycoDraw(g, vertical = True, suppress = True).drawing_obj.view_box for g in glycans[:3]]
    bottoms = [s + b[1] + b[3] for s, b in zip(shifts, boxes)]
    assert bottoms == pytest.approx([bottoms[0]] * 3)


@pytest.fixture
def mock_svg_file():
    return """<?xml version="1.0" encoding="utf-8" standalone="no"?>
<svg xmlns:xlink="http://www.w3.org/1999/xlink" width="500" height="500" xmlns="http://www.w3.org/2000/svg" version="1.1">
 <!-- nontransfected_1 -->
 <g transform="translate(158.979875 703.017187) scale(0.1 -0.1)">
  <path d="M 0 0 L 10 10" />
 </g>
 <!-- nontransfected_2 -->
 <g transform="translate(343.687875 703.017187) scale(0.1 -0.1)">
  <path d="M 5 5 L 15 15" />
 </g>
 <!-- Neu5Ac(a2-3)Gal(b1-3)GalNAc -->
 <g transform="translate(486.77 252.656302) scale(0.1 -0.1)">
  <path d="M 5 5 L 15 15" />
 </g>
 <!-- Gal(b1-3)[Neu5Ac(a2-6)]GalNAc -->
 <g transform="translate(486.77 428.480969) scale(0.1 -0.1)">
  <path d="M 5 5 L 15 15" />
 </g>
 <!-- Gal(b1-4)GlcNAc(b1-6)[Gal(b1-3)]GalNAc -->
 <g transform="translate(486.77 604.305635) scale(0.1 -0.1)">
  <path d="M 5 5 L 15 15" />
 </g>
 <!-- Samples -->
 <g transform="translate(32.023875 150.666938) scale(0.1 -0.1)">
  <path d="M 0 0 L 10 10" />
 </g>
 <!-- Glycans -->
 <g transform="translate(130.877438 92.943625) rotate(-90) scale(0.1 -0.1)">
  <path d="M 0 0 L 10 10" />
 </g>
 <!-- glycan -->
 <g transform="translate(702.904375 441.186437) rotate(-90) scale(0.1 -0.1)">
  <path d="M 0 0 L 10 10" />
 </g>
</svg>"""


def test_annotate_figure(mock_svg_file):
   # Test basic annotation
    result = annotate_figure(mock_svg_file)
    assert isinstance(result, str)
    assert "svg" in result
    # Test with glycan size
    result = annotate_figure(mock_svg_file, glycan_size="small")
    assert isinstance(result, str)
    # Test with compact mode
    result = annotate_figure(mock_svg_file, compact=True)
    assert isinstance(result, str)
    # A glyco-regex motif, whose '!' is a lookbehind rather than a negation, stays a text label instead of crashing GlycoDraw
    result = annotate_figure(mock_svg_file.replace('nontransfected_1', 'Nglycan_hybrid'))
    assert '<!-- Nglycan_hybrid -->' in result
    # Test with differential expression results
    de_results = pd.DataFrame({
        'Glycan': ['Neu5Ac(a2-3)Gal(b1-3)GalNAc', 'Gal(b1-3)[Neu5Ac(a2-6)]GalNAc',
                   'Gal(b1-4)GlcNAc(b1-6)[Gal(b1-3)]GalNAc'],
        'Log2FC': [2.0, 1.7, 1.4],
        'corr p-val': [0.01, 0.03, 0.001]
    })
    result = annotate_figure(mock_svg_file, scale_by_DE_res=de_results)
    assert isinstance(result, str)
    # an SVG from elsewhere grows to hold the glycans by its right edge, as a viscose page does
    out = annotate_figure(mock_svg_file)
    width = float(re.search(r'<svg[^>]*?width="([\d.]+)"', out).group(1))
    assert width > 500 and all(float(x) + float(s) * float(w) <= width for x, s, w in re.findall(
        r'<g transform="translate\(([-\d.]+) [-\d.]+\) scale\(([\d.]+) [\d.]+\)">\s*<svg[^>]*?width="([\d.]+)"', out))
    annotate_figure(mock_svg_file, filepath="test.pdf")
    assert Path("test.pdf").exists()
    annotate_figure(mock_svg_file, filepath="test.svg")
    assert Path("test.svg").exists()
    annotate_figure(mock_svg_file, filepath = "test.png")
    assert Path("test.png").exists()
    with pytest.raises(ValueError):
        annotate_figure(mock_svg_file, filepath = "test.jpg")
    # A 'Terminal_...' label, a motif name, a label without a transform, and one without a translate
    odd_labels = ('<svg width="500" height="500">'
                  '<!-- Terminal_Gal(b1-4)GlcNAc -->\n<g transform="translate(100 100)"><path d="M 0 0 L 1 1"/></g>'
                  '<!-- LewisX -->\n<g transform="translate(200 200)"><path d="M 0 0 L 1 1"/></g>'
                  '<!-- Gal(b1-4)Glc -->\n<g><path d="M 0 0 L 1 1"/></g>'
                  '<!-- Man(a1-3)Man -->\n<g transform="rotate(-90)"><path d="M 0 0 L 1 1"/></g>'
                  '</svg>')
    assert isinstance(annotate_figure(odd_labels), str)
    with pytest.raises(ValueError, match = 'corr p-val'):  # scaling needs the significance column of get_differential_expression
        annotate_figure(mock_svg_file, scale_by_DE_res = de_results.drop(columns = 'corr p-val'))
    # A viscose page ends at what it holds, which is at least what it needs without its glycan labels
    viscose_svg = ('<svg xmlns="http://www.w3.org/2000/svg" width="900" height="300" viewBox="0 0 900 300">\n'
                   '<metadata>viscose</metadata>\n'
                   '<rect width="900" height="300" fill="#FFFFFF" data-width-unlabeled="400.00" />\n'
                   '<!-- LABEL -->\n<g transform="translate(X 100)" data-right="800.00"><path d="M 0 0 L 1 1"/></g>\n</svg>')
    glycan = 'Neu5Ac(a2-3)Gal(b1-3)GalNAc'
    page_width = lambda svg: float(re.search(r'<svg[^>]*?width="([\d.]+)"', svg).group(1))
    assert page_width(annotate_figure(viscose_svg.replace('LABEL', glycan).replace('X', '100'))) == 400
    result = annotate_figure(viscose_svg.replace('LABEL', glycan).replace('X', '500'))
    assert 500 < page_width(result) < 800 and 'data-width-unlabeled' not in result
    assert f'viewBox="0 0 {page_width(result):.2f} 300"' in result and f'<rect width="{page_width(result):.2f}"' in result
    # A label left as text keeps its room
    assert page_width(annotate_figure(viscose_svg.replace('LABEL', 'not_a_glycan').replace('X', '500'))) == 804
    # A lone glycan stays on the page, as several do
    assert annotate_figure(viscose_svg.replace('LABEL', glycan).replace('X', '890').replace('data-width-unlabeled="400.00"',
                                                                                            'data-width-unlabeled="900.00"')).count('translate(890') == 0
    # On a dark page, such as viscose draws in dark mode, a glycan is a die-cut sticker, its symbols where a plain drawing's would be
    cut = r'<g fill="[^"]*" stroke="[^"]*" stroke-linecap="round" stroke-linejoin="round">'
    spot = lambda svg: [float(v) for v in re.search(r'<g transform="translate\(([\d.]+) ([\d.]+)\) scale', svg).groups()]
    light = annotate_figure(viscose_svg.replace('LABEL', glycan).replace('X', '100'))
    dark = annotate_figure(viscose_svg.replace('LABEL', glycan).replace('X', '100').replace('#FFFFFF', '#1A1113'))
    assert not re.search(cut, light) and re.search(cut, dark)
    assert np.allclose(np.array(spot(dark)) + (0.45 - 0.2) * 50 * 0.2, spot(light))


def test_process_per_residue():
    # Test linear glycan
    values = [1, 2, 3]
    assert process_per_residue("Gal(b1-4)GlcNAc(b1-2)Man", values, "Gal(b1-4)GlcNAc(b1-2)Man") == {0: 1, 2: 2, 4: 3}
    # Test branched glycan
    values = [1, 2, 3, 4]
    assert process_per_residue("Fuc(a1-3)[Gal(b1-4)]GlcNAc(b1-2)Man", values, "Fuc(a1-3)[Gal(b1-4)]GlcNAc(b1-2)Man") == {0: 1, 2: 2, 4: 3, 6: 4}
    # Test branch-branched glycan; drawing reorders the sequence, so every value has to follow its own residue
    values = [1, 2, 3, 4, 5, 6]
    assert process_per_residue("Gal(b1-4)GlcNAc(b1-2)[Fuc(a1-3)[Gal(b1-4)]GlcNAc(b1-4)]Man", values,
                               "Fuc(a1-3)[Gal(b1-4)]GlcNAc(b1-4)[Gal(b1-4)GlcNAc(b1-2)]Man") == {0: 4, 2: 5, 4: 1, 6: 2, 8: 3, 10: 6}
    # One value per monosaccharide, no more and no less
    with pytest.raises(ValueError):
        process_per_residue("Gal(b1-4)GlcNAc", [0.1], "Gal(b1-4)GlcNAc")
    # An anchored floating bit lists every alternative, but draws one residue
    anchored = "{Fuc^(a1-3)[Gal(b1-4)]GlcNAc|GlcNAc(b1-4)[Fuc^(a1-6)]GlcNAc}Gal(b1-4)GlcNAc(b1-2)Man(a1-3)[Man(a1-6)]Man(b1-4)GlcNAc(b1-4)GlcNAc"
    assert len(process_per_residue(anchored, list(range(8)), anchored)) == 8
    assert process_per_linkage(anchored, [6], anchored)[13]
    # glycan_to_nxGraph numbers floating parts after the main part, though they are written first, so a reordered sequence with a floating part has to be mapped by written position
    floating, reordered = "{Neu5Ac(a2-3)}Gal(b1-4)[Fuc(a1-3)]GlcNAc", "{Neu5Ac(a2-3)}Fuc(a1-3)[Gal(b1-4)]GlcNAc"
    assert process_per_residue(reordered, [1, 2, 3, 4], floating) == {0: 1, 2: 3, 4: 2, 6: 4}
    assert process_per_linkage(reordered, [1], floating) == {1: False, 3: False, 5: True}
    # Arrays and Series have no truth value
    GlycoDraw(anchored, per_residue = np.linspace(0, 1, 8), highlight_linkages = np.array([1, 2]), suppress = True)


def test_glycodraw_per_residue_and_linkage_placement():
    # Branch levels are ordered by graph traversal, so values placed by position within a level land on the wrong residue or run off the end of a shorter branch
    deep = "Fuc(a1-3/4)[Gal(b1-3/4)]GlcNAc(b1-2)[Fuc(a1-3/4)[Gal(b1-3/4)]GlcNAc(b1-4/6)]Man(a1-3/6)[Fuc(a1-3/4)[Gal(b1-3/4)]GlcNAc(b1-2)Man(a1-3/6)][GlcNAc(b1-4)]Man(b1-4)GlcNAc(b1-4)[Fuc(a1-6)]GlcNAc"
    assert GlycoDraw(deep, per_residue = list(range(1, deep.count('(') + 2)), suppress = True).as_svg()
    # Every linkage of the sequence reaches exactly the bond it belongs to, the ones inside a branch included
    branched = "Gal(b1-4)GlcNAc(b1-2)Man(a1-3)[Neu5Ac(a2-6)Gal(b1-4)GlcNAc(b1-2)Man(a1-6)]Man(b1-4)GlcNAc(b1-4)GlcNAc"
    for k in range(branched.count('(')):
        svg = GlycoDraw(branched, highlight_linkages = [k], suppress = True).as_svg()
        assert len([p for p in re.findall(r'<path[^>]*>', svg) if 'snfg-linkage' in p and '#C23537' in p]) == 1
    with pytest.raises(ValueError):  # an index past the last linkage would otherwise highlight nothing
        GlycoDraw(branched, highlight_linkages = [branched.count('(')], suppress = True)
    # Floating and anchored bits are drawn apart from the main chain, and their values and highlights used to be dropped there
    floating = "{Gal(b1-4)[Fuc(a1-3)]GlcNAc(b1-?)}{Neu5Ac(a2-3)}Gal(b1-4)GlcNAc"
    svg = GlycoDraw(floating, per_residue = [0, 1, 0, 0.5, 0, 0], highlight_linkages = [1, 3], suppress = True).as_svg()
    assert svg.count('<radialGradient') == 2
    assert len([p for p in re.findall(r'<path[^>]*>', svg) if 'snfg-linkage' in p and '#C23537' in p]) == 2
    # Identical bits are only merged into one '2x' symbol when their values agree
    assert '2x' in GlycoDraw("{Fuc(a1-2)}{Fuc(a1-2)}Gal(b1-4)GlcNAc", per_residue = [1, 1, 0, 0], suppress = True).as_svg()
    assert '2x' not in GlycoDraw("{Fuc(a1-2)}{Fuc(a1-2)}Gal(b1-4)GlcNAc", per_residue = [1, 0, 0, 0], suppress = True).as_svg()
    anchored = "{Gal(b1-4)[Fuc^(a1-3)]GlcNAc|GlcNAc(b1-4)[Fuc^(a1-6)]GlcNAc}Gal(b1-4)GlcNAc(b1-2)Man(a1-3)[Man(a1-6)]Man(b1-4)GlcNAc(b1-4)GlcNAc"
    svg = GlycoDraw(anchored, per_residue = [1] + [0] * 7, highlight_linkages = [0], suppress = True).as_svg()
    assert svg.count('<radialGradient') == 2  # one per ghost copy
    assert len([p for p in re.findall(r'<path[^>]*>', svg) if 'stroke-dasharray' in p and '#C23537' in p]) == 2


def test_glycodraw_highlight_residues():
    # Residues outside highlight_residues and linkages not between two highlighted residues are faded as outside highlight_motif, a highlighted
    # linkage stays visible in red, and the canvas is the plain one, so a highlighted drawing can replace the plain one without moving anything
    g = "Fuc(a1-2)Gal(b1-4)GlcNAc(b1-6)[GlcNAc(a1-4)Gal(b1-3)]GalNAc"
    plain, svg = GlycoDraw(g, suppress = True).as_svg(), GlycoDraw(g, highlight_residues = [0, 1, 2], highlight_linkages = [2], suppress = True).as_svg()
    assert re.search(r'viewBox="[^"]*"', plain).group(0) == re.search(r'viewBox="[^"]*"', svg).group(0) and svg != plain
    assert len([p for p in re.findall(r'<path[^>]*>', svg) if 'snfg-linkage' in p and '#C23537' in p]) == 1
    assert svg.count('#FFF6DE') > plain.count('#FFF6DE')  # faded yellow: the core GalNAc and the 3-arm Gal
    # Arrays work too, and an empty list fades everything
    assert GlycoDraw(g, highlight_residues = np.array([0, 1]), suppress = True).as_svg() != GlycoDraw(g, highlight_residues = [], suppress = True).as_svg()


def test_glycodraw_label_crowding():
    # (font size, anchor, startOffset, text) of every linkage and modification label
    label = re.compile(
        r'<text font-size="([\d.]+)"[^>]*text-anchor="(\w+)"[^>]*><textPath[^>]*startOffset="([^"]+)">'
        r'\s*<tspan dy="[^"]+">([^<]*)<')
    # Labels that collide with nothing keep their default size and spot, in either orientation
    nglycan = "Neu5Ac(a2-3)Gal(b1-4)GlcNAc(b1-2)Man(a1-3)[Man(a1-6)]Man(b1-4)GlcNAc(b1-4)[Fuc(a1-6)]GlcNAc"
    for vertical in (False, True):
        svg = GlycoDraw(nglycan, vertical = vertical, suppress = True).as_svg()
        assert {k[:3] for k in label.findall(svg)} == {('20.0', 'middle', '50%')}
    # A linkage label running into a converging bond slides along its own bond, the others stay put
    svg = GlycoDraw("Man(a1-3)[Xyl(b1-2)][Man(a1-6)]Man", suppress = True).as_svg()
    found = {k[3]: k for k in label.findall(svg)}
    assert found['α 3'][2] != '50%' and found['α 6'][2] == found['β 2'][2] == '50%'
    # Long modification labels on neighbouring residues shrink until they clear each other
    svg = GlycoDraw("Gal2Ac3Ac4Ac6Ac(b1-4)Gal2Ac3Ac6Ac(b1-4)Glc2Ac3Ac6Ac", suppress = True).as_svg()
    sizes = [float(k[0]) for k in label.findall(svg) if 'Ac' in k[3]]
    assert min(sizes) < 17.5 and max(sizes) == 17.5
    # In compact mode a residue with another symbol right above moves its label beside itself
    svg = GlycoDraw("GlcOMe(b1-2)[AraOMe(a1-3)]GlcOMe", compact = True, suppress = True).as_svg()
    assert ('14.0', 'start', '0.0000%', 'Me') in label.findall(svg)
    # In vertical mode the label of a tucked Fuc would run into its parent, so it goes above the Fuc instead
    svg = GlycoDraw("Fuc2Me4Me(?1-?)Rha(?1-?)Rha2Me", vertical = True, suppress = True).as_svg()
    assert ('17.5', 'middle', '50.0000%', '2Me4Me') in label.findall(svg)
    # Hemmed in on every side, a label stays where it was rather than moving somewhere just as bad
    svg = GlycoDraw("Fuc(a1-3/4)[Gal(b1-3/4)]GlcNAc6S(b1-3)[GlcNAc(b1-6)]GalNAc", vertical = True, compact = True,
                    suppress = True).as_svg()
    assert label.findall(svg) == [('17.5', 'start', '0', '6S')]
    # Free-standing text such as a repeat count is an obstacle as well
    assert '>n</text>' in GlycoDraw("GlcNAc(b1-4)GlcA(b1-3)", repeat = True, suppress = True).as_svg()
    # O marks an O-linked substituent and goes, but the O of a name such as Ole stays
    svg = GlycoDraw("Glc1Ole(b1-4)GlcOMe", suppress = True).as_svg()
    assert [k[3] for k in label.findall(svg)][1:] == ['Me', '1Ole']


try:
    from rdkit import Chem
    RDKIT_AVAILABLE = True
except ImportError:
    RDKIT_AVAILABLE = False


@pytest.mark.skipif(not RDKIT_AVAILABLE, reason="RDKit not installed")
def test_add_colors_to_map():
    # Test color assignment
    cols = {}
    els = [1, 2, 3]
    add_colors_to_map(els, cols, 0, alpha=True)
    assert len(cols) == 3
    assert all(isinstance(v, list) for v in cols.values())


def get_clean_drawing():
    return draw.Drawing(200, 200)


def test_draw_hex():
    # Test basic hexagon drawing
    mock_drawing = get_clean_drawing()
    draw_hex(1.0, 1.0, 50, col_dict_base, mock_drawing)
    # Verify drawing has 1 element (the filled hexagon)
    assert len(mock_drawing.all_elements()) == 1
    # Test with custom color
    mock_drawing = get_clean_drawing()
    draw_hex(1.0, 1.0, 50, col_dict_base, mock_drawing, color='snfg_red')
    assert len(mock_drawing.all_elements()) == 1


def test_is_jupyter():
  # Test basic functionality
  result = is_jupyter()
  assert isinstance(result, bool)


def test_draw_bracket():
    # Test basic bracket drawing
    mock_drawing = get_clean_drawing()
    draw_bracket(1.0, [0.0, 2.0], mock_drawing, 'right', 50, 'show')
    # Verify drawing has expected elements (vertical line + 2 horizontal lines)
    assert len(mock_drawing.all_elements()) == 1
    # Test left-facing bracket
    mock_drawing = get_clean_drawing()
    draw_bracket(1.0, [0.0, 2.0], mock_drawing, 'left', 50, 'show')
    assert len(mock_drawing.all_elements()) == 1
    # Test with rotation
    mock_drawing = get_clean_drawing()
    draw_bracket(1.0, [0.0, 2.0], mock_drawing, 'right', 50, 'show', 45)
    assert len(mock_drawing.all_elements()) == 1


def test_display_svg_with_matplotlib():
    # Create simple SVG
    test_svg = """<?xml version="1.0" encoding="UTF-8"?>
<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink"
     width="200" height="110" viewBox="-150.0 -55.0 200 110">
<defs>
<path d="M-100,0 L0,0" stroke-width="4.0" stroke="#000000" id="d0" />
<path d="M-50,25.0 L50,25.0" stroke-width="0" id="d1" />
<path d="M-150,25.0 L-50,25.0" stroke-width="0" id="d2" />
</defs>
<g transform="rotate(0 -50.0 0.0)">
<use xlink:href="#d0" />
<text font-size="20.0" text-anchor="middle" fill="#000000" valign="middle"><textPath xlink:href="#d0" startOffset="50%">
<tspan dy="-0.5em">β 3</tspan>
</textPath></text>
<rect x="-25.0" y="-25.0" width="50" height="50" fill="#FCC326" stroke-width="2.0" stroke="#000000" />
<use xlink:href="#d1" />
<text font-size="17.5" fill="#000000" text-anchor="middle"><textPath xlink:href="#d1" startOffset="50%"></textPath></text>
<circle cx="-100" cy="0" r="25.0" fill="#FCC326" stroke-width="2.0" stroke="#000000" />
<use xlink:href="#d2" />
<text font-size="17.5" fill="#000000" text-anchor="middle"><textPath xlink:href="#d2" startOffset="50%"></textPath></text>
</g>
</svg>"""
    # What is shown is a function giving the PNG, so nothing is rendered where nothing can show it
    with patch('viscose.show_png') as mock_png:
        display_svg_with_matplotlib(test_svg)
        display_svg_with_matplotlib(test_svg, sticker = True)
    assert mock_png.call_count == 2 and all(c.args[0]()[:8] == b'\x89PNG\r\n\x1a\n' for c in mock_png.call_args_list)


def test_draw_shape_hex():
    # Test basic hexose drawing
    mock_drawing = get_clean_drawing()
    draw_shape('Hex', 'snfg_white', 1.0, 1.0, col_dict_base, mock_drawing, dim=50)
    elements = mock_drawing.all_elements()
    # Should have: circle + text path + text for modification
    assert len(elements) == 3
    # Test with scalar
    mock_drawing = get_clean_drawing()
    draw_shape('Hex', 'snfg_white', 1.0, 1.0, col_dict_base, mock_drawing, dim=50, scalar=10)
    elements = mock_drawing.all_elements()
    assert len(elements) == 4
    # Test with modification
    mock_drawing = get_clean_drawing()
    draw_shape('Hex', 'snfg_white', 1.0, 1.0, col_dict_base, mock_drawing,
               modification='2S', dim=50)
    assert len(mock_drawing.all_elements()) == 3
    # Test with furanose
    mock_drawing = get_clean_drawing()
    draw_shape('Hex', 'snfg_white', 1.0, 1.0, col_dict_base, mock_drawing,
               furanose=True, dim=50)
    # Should have additional text elements for furanose indicator
    assert len(mock_drawing.all_elements()) == 5


def test_draw_shape_hexnac():
    # Test HexNAc drawing (square shape)
    mock_drawing = get_clean_drawing()
    draw_shape('HexNAc', 'snfg_yellow', 1.0, 1.0, col_dict_base, mock_drawing, dim=50)
    elements = mock_drawing.all_elements()
    # Should have: rectangle + text path + text for modification
    assert len(elements) == 3
    # Test furanose
    mock_drawing = get_clean_drawing()
    draw_shape('HexNAc', 'snfg_yellow', 1.0, 1.0, col_dict_base, mock_drawing, dim=50, furanose=True)
    elements = mock_drawing.all_elements()
    assert len(elements) == 5
    # Test with configuration
    mock_drawing = get_clean_drawing()
    draw_shape('HexNAc', 'snfg_yellow', 1.0, 1.0, col_dict_base, mock_drawing,
               conf='L-', dim=50)
    assert len(mock_drawing.all_elements()) == 5


def test_draw_shape_dHex():
    # Test dHex drawing (triangle)
    mock_drawing = get_clean_drawing()
    draw_shape('dHex', 'snfg_red', 1.0, 1.0, col_dict_base, mock_drawing, dim=50)
    elements = mock_drawing.all_elements()
    # Should have: triangle + text path + text for modification
    assert len(elements) == 3
    # Test furanose
    mock_drawing = get_clean_drawing()
    draw_shape('dHex', 'snfg_red', 1.0, 1.0, col_dict_base, mock_drawing, dim=50, furanose=True)
    elements = mock_drawing.all_elements()
    assert len(elements) == 5


def test_draw_shape_Pen():
    # Test Pentose drawing (star)
    mock_drawing = get_clean_drawing()
    draw_shape('Pen', 'snfg_red', 1.0, 1.0, col_dict_base, mock_drawing, dim=50)
    elements = mock_drawing.all_elements()
    # Should have: star + text path + text for modification
    assert len(elements) == 3
    # Test furanose
    mock_drawing = get_clean_drawing()
    draw_shape('Pen', 'snfg_red', 1.0, 1.0, col_dict_base, mock_drawing, dim=50, furanose=True)
    elements = mock_drawing.all_elements()
    assert len(elements) == 5


# Test cases structured as: (shape_name, color, expected_elements, description)
TEST_CASES = [
    ('HexN', 'snfg_green', 5, 'crossed square'),
    ('HexA_2', 'snfg_yellow', 5, 'divided diamond'),
    ('dHexNAc', 'snfg_yellow', 5, 'divided triangle'),
    ('ddHex', 'snfg_yellow', 3, 'flat rectangle'),
    ('dNon', 'snfg_red', 3, 'diamond'),
    ('ddNon', 'snfg_red', 3, 'flat diamond'),
    ('Unknown', 'snfg_red', 3, 'flat hexagon'),
    ('Assigned', 'snfg_red', 3, 'pentagon'),
    ('red_end', 'snfg_red', 2, 'reducing end'),
    ('free', 'snfg_red', 1, 'free end'),
    # Fragment drawings
    ('04X', 'snfg_red', 5, 'fragment'),
    ('15A', 'snfg_red', 5, 'fragment'),
    ('02A', 'snfg_red', 5, 'fragment'),
    ('13X', 'snfg_red', 5, 'fragment'),
    ('24X', 'snfg_red', 5, 'fragment'),
    ('35X', 'snfg_red', 5, 'fragment'),
    ('04A', 'snfg_red', 5, 'fragment'),
    ('15X', 'snfg_red', 5, 'fragment'),
    ('02X', 'snfg_red', 5, 'fragment'),
    ('13A', 'snfg_red', 5, 'fragment'),
    ('24A', 'snfg_red', 5, 'fragment'),
    ('35A', 'snfg_red', 5, 'fragment'),
    ('25A', 'snfg_red', 4, 'fragment'),
    ('03A', 'snfg_red', 4, 'fragment'),
    ('14X', 'snfg_red', 4, 'fragment'),
    ('25X', 'snfg_red', 4, 'fragment'),
    ('03X', 'snfg_red', 4, 'fragment'),
    ('14A', 'snfg_red', 4, 'fragment'),
    ('Z', 'snfg_red', 1, 'fragment'),
    ('Y', 'snfg_red', 1, 'fragment'),
    ('B', 'snfg_red', 1, 'fragment'),
    ('C', 'snfg_red', 2, 'fragment'),
]


@pytest.mark.parametrize("shape, color, expected_elements, description", TEST_CASES)
def test_draw_shape_simple(shape, color, expected_elements, description):
    mock_drawing = get_clean_drawing()
    draw_shape(shape, color, 1.0, 1.0, col_dict_base, mock_drawing, dim=50)
    elements = mock_drawing.all_elements()
    assert len(elements) == expected_elements, f"Shape {shape} ({description}) should have exactly {expected_elements} elements"


def test_add_sugar():
    # Test basic sugar addition
    mock_drawing = get_clean_drawing()
    add_sugar('Glc', mock_drawing, 1.0, 1.0, dim=50)
    assert len(mock_drawing.all_elements()) > 0
    # Test with modification
    mock_drawing = get_clean_drawing()
    add_sugar('GlcNAc', mock_drawing, 1.0, 1.0, modification='3S', dim=50)
    assert len(mock_drawing.all_elements()) > 0
    # Test with highlight
    mock_drawing = get_clean_drawing()
    add_sugar('Man', mock_drawing, 1.0, 1.0, highlight='show', dim=50)
    assert len(mock_drawing.all_elements()) > 0
    # Test unknown sugar
    mock_drawing = get_clean_drawing()
    add_sugar('UnknownSugar', mock_drawing, 1.0, 1.0, dim=50)
    # Should draw X shape for unknown sugars
    assert len(mock_drawing.all_elements()) == 1


def test_get_highlight_attribute():
    # Create test glycan graph
    G = glycan_to_nxGraph("Gal(b1-4)GlcNAc(b1-2)Man")
    # Test with no motif
    result = get_highlight_attribute(G, '')
    attrs = nx.get_node_attributes(result, 'highlight_labels')
    assert all(v == 'show' for v in attrs.values())
    # Test with specific motif
    result = get_highlight_attribute(G, 'GlcNAc(b1-2)Man')
    attrs = nx.get_node_attributes(result, 'highlight_labels')
    assert attrs[0] == 'hide'  # Gal should not be highlighted
    assert attrs[2] == 'show'  # GlcNAc should be highlighted
    assert attrs[4] == 'show'  # Man should be highlighted
    # Test with multiple matches
    G = glycan_to_nxGraph("Gal(b1-4)GlcNAc(b1-2)[Gal(b1-4)GlcNAc(b1-6)]Man")
    result = get_highlight_attribute(G, 'GlcNAc(b1-?)Man')
    attrs = nx.get_node_attributes(result, 'highlight_labels')
    assert attrs[0] == 'hide'  # Gal should not be highlighted
    assert attrs[2] == 'show'  # 1st GlcNAc should be highlighted
    assert attrs[6] == 'show'  # 2nd GlcNAc should be highlighted
    assert attrs[8] == 'show'  # Man should be highlighted
    # A glyco-regex marks all of its matches where they are, so only the Neu5Ac-Gal in front of GalNAc and both kinds of Gal
    glycan = glycan_to_nxGraph('Neu5Ac(a2-3)Gal(b1-4)GlcNAc(b1-6)[Neu5Ac(a2-3)Gal(b1-3)]GalNAc')
    shown = lambda motif: [n for n, d in get_highlight_attribute(glycan, motif).nodes(data = True) if d['highlight_labels'] == 'show']
    assert shown('rSia-Gal(?=-GalNAc)') == [6, 7, 8] and shown('rGal-[HexNAc]') == [2, 3, 4, 8, 9, 10]


def test_get_coordinates_and_labels():
    # Test basic linear glycan
    glycan = "GlcNAc(b1-4)GlcA"
    result = get_coordinates_and_labels(glycan, None)
    assert len(result) == 5  # Should return main chain, branch data, and node positions
    assert result[4] == {2: (0, 0, 0), 0: (0, 0, 1)}  # Maps graph nodes onto (lane, branch, index)
    # Check main chain data structure
    main_data = result[0]
    assert len(main_data) == 8  # Should have 8 components
    assert main_data[0] == ['GlcA', 'GlcNAc']  # Sugars
    assert len(main_data[1]) == 2  # x positions
    assert len(main_data[2]) == 2  # y positions
    # Test branched glycan
    glycan = "GlcNAc(b1-4)[Fuc(a1-3)]GlcA"
    result = get_coordinates_and_labels(glycan, None)
    assert len(result[1][0]) > 0  # Should have branch data
    # Test with highlight motif
    result = get_coordinates_and_labels(glycan, "Fuc(a1-3)GlcA")
    assert 'show' in result[0][-2]  # Check highlight attributes
    # An extended bisecting GlcNAc stays in line with the core Man, the a1-6 arm above it and the a1-3 arm below
    main, lv1 = get_coordinates_and_labels("GlcNAc(b1-2)Man(a1-3)[Gal(b1-3/4)GlcNAc(b1-4)][Man(a1-6)]Man(b1-4)GlcNAc(b1-4)[Fuc(a1-6)]GlcNAc", None)[:2]
    assert main[0] == ['GlcNAc', 'GlcNAc', 'Man', 'Man', 'GlcNAc'] and lv1[0][:2] == [['GlcNAc', 'Gal'], ['Man']]
    core_y = main[2][2]
    assert lv1[2][0] == [core_y, core_y] and lv1[2][1][0] < core_y < main[2][3]
    # A β6 GlcNAc branch on Man(b1-4) is no bisect and stays above the chain
    main, lv1 = get_coordinates_and_labels("Gal(b1-4)GlcNAc(b1-3)[Gal(b1-4)GlcNAc(b1-6)]Man(b1-4)GlcNAc", None)[:2]
    assert all(y < main[2][1] for y in lv1[2][0])


def test_add_bond():
    # Test basic bond
    mock_drawing = get_clean_drawing()
    add_bond(0, 1, 0, 0, mock_drawing, dim=50)
    assert len(mock_drawing.all_elements()) == 1  # Line
    # Test with label
    mock_drawing = get_clean_drawing()
    add_bond(0, 1, 0, 0, mock_drawing, label='β1-4', dim=50)
    assert len(mock_drawing.all_elements()) == 2  # Line + text path
    # Test with highlight
    mock_drawing = get_clean_drawing()
    add_bond(0, 1, 0, 0, mock_drawing, highlight='hide', dim=50)
    assert len(mock_drawing.all_elements()) == 1
    # Test compact mode
    mock_drawing = get_clean_drawing()
    add_bond(0, 1, 0, 0, mock_drawing, compact=True, dim=50)
    assert len(mock_drawing.all_elements()) == 1


def test_process_bonds_2():
    # Test alpha linkages
    assert process_bonds(['a1']) == ['α 1']
    # Test beta linkages
    assert process_bonds(['b1']) == ['β 1']
    # Test unknown linkages
    assert process_bonds(['?1']) == [' 1']
    # Test multiple linkages
    assert process_bonds(['a1', 'b2']) == ['α 1', 'β 2']
    # Test nested linkages
    assert process_bonds([['a1', 'b2'], ['a3']]) == [['α 1', 'β 2'], ['α 3']]


def test_preprocess_data():
    # Create test dataframe
    df = pd.DataFrame({
        'glycan': ['Gal(b1-4)GlcNAc', 'Man(a1-6)Man'],
        'sample1': [10, 20],
        'sample2': [15, 25],
        'sample3': [12, 22],
        'sample4': [18, 28]
    })
    group1 = ['sample1', 'sample2']
    group2 = ['sample3', 'sample4']
    # Test basic preprocessing
    df_trans, df_org, g1, g2 = preprocess_data(df, group1, group2, impute=False)
    assert isinstance(df_trans, pd.DataFrame)
    assert isinstance(df_org, pd.DataFrame)
    assert g1 == group1
    assert g2 == group2
    # The glycan column is detected by name, not by position
    shifted = df.copy()
    shifted.insert(0, 'run_id', range(len(shifted)))
    _, df_org_shifted, _, _ = preprocess_data(shifted, group1, group2, impute = False)
    assert set(df_org_shifted.index) == set(df['glycan'])
    # The containment DAG costs an n^2 isomorphism sweep, so callers that never read it can skip it
    _, no_dag, _, _ = preprocess_data(df, group1, group2, motifs = True, motif_dag = False)
    assert 'motif_dag' not in no_dag.attrs
    # Test with motifs
    df_trans, df_org, g1, g2 = preprocess_data(df, group1, group2, motifs = True)
    assert 'motif_dag' in df_org.attrs
    assert 'Terminal_LacNAc_type2' in df_trans.index
    assert 'Man' in df_trans.index
    try:
        df_trans, df_org, g1, g2 = preprocess_data(df, group1, group2, transform="wrong")
        return False
    except ValueError:
        pass
    df_big = sample_comp_glycomics_data()
    g1_big = [k for k in df_big.columns if 'control' in k]
    g2_big = [k for k in df_big.columns if 'tumor' in k]
    df_trans, df_org, _, _ = preprocess_data(df_big, g1_big, g2_big, motifs = True, transform = "ALR", impute = False)
    assert isinstance(df_trans, pd.DataFrame)
    # Groups are only inferred from a GlycoDataFrame that carries contrasts
    with pytest.raises(ValueError):
        preprocess_data(df, [], [])
    # Sample names that are not columns, or indices past the last column, are named in the error
    for bad in [['sample3', 'typo'], [3, 40]]:
        with pytest.raises(ValueError, match = "are not in the input"):
            preprocess_data(df, group1 = group1, group2 = bad, impute = False)
    gp = pd.DataFrame({'ID': ['P1_10_H5N4', 'P1_10_H5N4F1', 'P1_10_H4N4', 'P2_20_H3N4', 'P2_20_H5N2'],
                       'a1': [5.0, 3.0, 2.0, 1.0, 1.0], 'a2': [6.0, 2.0, 2.0, 1.0, 2.0], 'a3': [5.0, 3.0, 1.0, 2.0, 1.0],
                       'b1': [9.0, 0.5, 0.5, 1.0, 1.0], 'b2': [10.0, 0.4, 0.6, 2.0, 1.0], 'b3': [9.0, 0.6, 0.4, 1.0, 2.0]})
    for kwargs in [{'paired': True}, {'transform': 'Nothing'}]:
        assert preprocess_data(gp, group1 = ['a1', 'a2', 'a3'], group2 = ['b1', 'b2', 'b3'], glycoproteomics = True, impute = False, **kwargs)[0].shape == (5, 6)


def test_file_loading_branches(tmp_path):
    df = pd.DataFrame({
        'glycan': ['Gal(b1-4)GlcNAc', 'Man(a1-6)Man'],
        'sample1': [10, 20], 'sample2': [15, 25],
        'sample3': [12, 22], 'sample4': [18, 28]
    })
    group1, group2 = ['sample1', 'sample2'], ['sample3', 'sample4']
    df.to_csv(tmp_path / "test.csv", index=False)
    df.to_csv(tmp_path / "test.tsv", index=False, sep="\t")
    df.to_excel(tmp_path / "test.xlsx", index=False)
    for ext in ["csv", "tsv", "xlsx"]:
        df_t, _, _, _ = preprocess_data(str(tmp_path / f"test.{ext}"), group1, group2, impute=False)
        assert isinstance(df_t, pd.DataFrame)
    pvals_df = pd.DataFrame({'glycan': ['Gal(b1-4)GlcNAc']*8, 'target': [2.5]*4 + [-2.5]*4})
    pvals_df.to_csv(tmp_path / "pvals.csv", index=False)
    pvals_df.to_csv(tmp_path / "pvals.tsv", index=False, sep="\t")
    pvals_df.to_excel(tmp_path / "pvals.xlsx", index=False)
    for ext in ["csv", "tsv", "xlsx"]:
        result = get_pvals_motifs(str(tmp_path / f"pvals.{ext}"))
        assert isinstance(result, pd.DataFrame)
    res_df = pd.DataFrame({'p-val': [0.01, 0.05], 'Glycan': ['A', 'B'],
                           'Log2FC': [1.0, -0.5], 'corr p-val': [0.03, 0.06],
                           'Mean abundance': [0.3, 0.4], 'Effect size': [0.5, -0.2]})
    res_df.to_csv(tmp_path / "res.csv", index=False)
    get_pval_distribution(str(tmp_path / "res.csv"))
    get_ma(str(tmp_path / "res.csv"))
    get_volcano(str(tmp_path / "res.csv"), annotate_volcano = False)
    cov_df = pd.DataFrame({'glycan': ['Gal(b1-4)GlcNAc'], 's1': [10.0], 's2': [0.0]})
    cov_df.to_csv(tmp_path / "cov.csv", index=False)
    cov_df.to_csv(tmp_path / "cov.tsv", index=False, sep="\t")
    cov_df.to_excel(tmp_path / "cov.xlsx", index=False)
    for ext in ["csv", "tsv", "xlsx"]:
        get_coverage(str(tmp_path / f"cov.{ext}"))
    for ext in ["csv", "tsv", "xlsx"]:
        get_heatmap(str(tmp_path / f"test.{ext}"))
        # get_pca — reuses test.* files; groups list drives column slicing
    for ext in ["csv", "tsv", "xlsx"]:
        get_pca(str(tmp_path / f"test.{ext}"), groups = [1, 1, 2, 2])
        # get_time_series — needs sample columns in 'ID_hN_rN' format
    ts_df = pd.DataFrame({
        'glycan': ['Gal(b1-4)GlcNAc', 'Man(a1-6)Man'],
        'T1_h5_r1': [10.0, 20.0], 'T1_h5_r2': [15.0, 25.0],
        'T2_h10_r1': [12.0, 22.0], 'T2_h10_r2': [18.0, 28.0]
    })
    ts_df.to_csv(tmp_path / "ts.csv", index = False)
    ts_df.to_csv(tmp_path / "ts.tsv", index = False, sep = "\t")
    ts_df.to_excel(tmp_path / "ts.xlsx", index = False)
    for ext in ["csv", "tsv", "xlsx"]:
        result = get_time_series(str(tmp_path / f"ts.{ext}"), impute = False)
        assert isinstance(result, pd.DataFrame)
    # get_jtk — 2 timepoints × 2 replicates, period=24 at interval=12 gives period/interval=2=timepoints
    jtk_df = pd.DataFrame({
        'glycan': ['Gal(b1-4)GlcNAc', 'Man(a1-6)Man'],
        'r1_t1': [10.0, 20.0], 'r2_t1': [15.0, 25.0],
        'r1_t2': [12.0, 22.0], 'r2_t2': [18.0, 28.0]
    })
    jtk_df.to_csv(tmp_path / "jtk.csv", index = False)
    jtk_df.to_csv(tmp_path / "jtk.tsv", index = False, sep = "\t")
    jtk_df.to_excel(tmp_path / "jtk.xlsx", index = False)
    for ext in ["csv", "tsv", "xlsx"]:
        result = get_jtk(str(tmp_path / f"jtk.{ext}"), timepoints = 2, interval = 12, periods = [24])
        assert isinstance(result, pd.DataFrame)


def test_get_pvals_motifs():
    # Create test data with multiple glycans and varied z-scores
    glycans = [
        'Gal(b1-4)GlcNAc',
        'Man(a1-6)Man',
        'Neu5Ac(a2-6)Gal(b1-4)GlcNAc',
        'Fuc(a1-3)GlcNAc',
        'GalNAc(b1-4)GlcNAc',
        'Man(a1-3)[Man(a1-6)]Man',
        'Gal(b1-4)GlcNAc(b1-2)Man',
        'Fuc(a1-2)Gal(b1-4)GlcNAc'
    ]
    # Create z-scores with clear separation for testing
    np.random.seed(42)  # For reproducibility
    n_samples = len(glycans) * 4  # Total number of rows needed
    n_high = n_samples // 2
    n_low = n_samples - n_high
    # Create multiple samples per glycan, with the glycans that carry LacNAc as the high ones: a value belongs to a glycan, whose motifs are the same in every row it appears in
    df = pd.DataFrame({
        'glycan': glycans * 4,  # Replicate each glycan 4 times
        'target': np.where(np.tile(['Gal(b1-4)GlcNAc' in g for g in glycans], 4),
                           np.random.normal(2.5, 0.5, n_samples), np.random.normal(-2.5, 0.5, n_samples))
    })
    # Test basic functionality with default parameters
    results = get_pvals_motifs(df, zscores=True)
    # Check results structure
    assert isinstance(results, pd.DataFrame)
    assert 'motif' in results.columns
    assert 'pval' in results.columns
    assert 'corr_pval' in results.columns
    assert 'effect_size' in results.columns
    # Should find some significant motifs
    assert len(results) > 0
    assert any(results['corr_pval'] < 0.05)
    # Effect sizes should be non-zero
    assert not all(results['effect_size'] == 0)
    # Test with different feature sets
    results_known = get_pvals_motifs(df, feature_set = ['known'])
    assert len(results_known) > 0
    # The containment DAG is already built here, so the same decomposition the differential functions report is available
    for col in ('Explained by', 'Redistribution p-val', 'Residual p-val', 'Residual effect size'):
        assert col in results_known.columns
    assert (results_known['Explained by'] != '').any()
    assert 'Explained by' in get_pvals_motifs(df, feature_set = ['known'], grouped_BH = False,
                                              moderate_variance = False).columns
    # grouped_BH corrects within the motif families of the containment DAG, never below the raw p-value
    grouped = get_pvals_motifs(df, feature_set = ['known'], grouped_BH = True)
    assert set(grouped['motif']) == set(results_known['motif']) and (grouped['corr_pval'] >= grouped['pval'] - 1e-12).all()
    results_terminal = get_pvals_motifs(df, feature_set=['terminal1'])
    assert len(results_terminal) > 0
    # Test with different threshold
    results_thresh = get_pvals_motifs(df, thresh=1.0)
    assert isinstance(results_thresh, pd.DataFrame)
    assert len(results_thresh) > 0
    high_scores = np.random.normal(100, 10, n_high)  # Above threshold
    low_scores = np.random.normal(10, 2, n_low)   # Below threshold
    df = pd.DataFrame({
        'glycan': glycans * 4,  # Replicate each glycan 4 times
        'target': np.concatenate([high_scores, low_scores])  # Mix high and low z-scores
    })
    results = get_pvals_motifs(df, zscores=False, thresh=0.5)
    df = pd.DataFrame({
        'glycan': glycans * 4,  # Replicate each glycan 4 times
        'target1': np.concatenate([high_scores, low_scores]),  # Mix high and low z-scores
        'target2': np.concatenate([low_scores, high_scores]),  # Mix high and low z-scores
        'target3': np.concatenate([low_scores, high_scores])  # Mix high and low z-scores
    })
    results = get_pvals_motifs(df, zscores=False, thresh=0.5, multiple_samples=True)


def sample_comp_glycomics_data():
    """
    Creates a sample glycomics dataset for testing purposes.
    Contains 5 glycans across 6 pairs of control/tumor samples.
    """
    data = {
        'glycan': [
            'Gal(b1-3)GalNAc',
            'Neu5Ac(a2-3)Gal(b1-3)GalNAc',
            'Fuc(a1-2)Gal(b1-3)GalNAc',
            'Neu5Ac(a2-6)GalNAc',
            'Fuc(a1-2)Gal'
        ]
    }
    # Set random seed for reproducibility
    np.random.seed(42)
    # Generate control and tumor columns for 6 samples
    for i in range(1, 7):
        # Control samples: relatively stable values with some variation
        data[f'control_{i}'] = [
            np.random.normal(1.5, 0.2),  # Stable baseline
            np.random.normal(20.0, 2.0),  # High abundance
            np.random.normal(15.0, 1.5),  # Medium-high abundance
            np.random.normal(8.0, 1.0),   # Medium abundance
            np.random.normal(2.0, 0.3)    # Low abundance
        ]
        # Tumor samples: showing some consistent changes from control
        data[f'tumor_{i}'] = [
            np.random.normal(0.8, 0.2),   # Typically decreased
            np.random.normal(30.0, 3.0),  # Typically increased
            np.random.normal(7.0, 1.0),   # Typically decreased
            np.random.normal(12.0, 1.5),  # Typically increased
            np.random.normal(1.5, 0.3)    # Slightly decreased
        ]
    return pd.DataFrame(data)


def sample_grouped_BH_data():
    """
    Creates a sample glycomics dataset specifically for testing grouped BH correction.
    Contains glycans with clear Sia/Fuc groupings and enough samples per group.
    """
    data = {
        'glycan': [
            # Sia only glycans
            'Neu5Ac(a2-3)Gal(b1-4)GlcNAc',
            'Neu5Ac(a2-6)Gal(b1-4)GlcNAc',
            'Neu5Ac(a2-3)Gal(b1-3)GalNAc',
            # Fuc only glycans
            'Fuc(a1-2)Gal(b1-4)GlcNAc',
            'Fuc(a1-3)Gal(b1-4)GlcNAc',
            'Fuc(a1-2)Gal(b1-3)GalNAc',
            # Both Sia and Fuc
            'Neu5Ac(a2-3)Gal(b1-4)[Fuc(a1-3)]GlcNAc',
            'Neu5Ac(a2-6)Gal(b1-4)[Fuc(a1-3)]GlcNAc',
            'Fuc(a1-2)Gal(b1-3)[Neu5Ac(a2-6)]GalNAc',
            # Neither (rest)
            'Gal(b1-4)GlcNAc',
            'Gal(b1-3)GalNAc',
            'GlcNAc(b1-3)Gal'
        ]
    }
    # Generate control and tumor columns for 6 samples
    np.random.seed(42)  # For reproducibility
    for i in range(1, 7):
        # Control samples
        data[f'control_{i}'] = [
            # Sia group - generally high abundance
            np.random.normal(20.0, 2.0),
            np.random.normal(18.0, 2.0),
            np.random.normal(22.0, 2.0),
            # Fuc group - medium abundance
            np.random.normal(10.0, 1.0),
            np.random.normal(12.0, 1.0),
            np.random.normal(11.0, 1.0),
            # SiaFuc group - very high abundance
            np.random.normal(30.0, 3.0),
            np.random.normal(32.0, 3.0),
            np.random.normal(28.0, 3.0),
            # Rest group - low abundance
            np.random.normal(2.0, 0.3),
            np.random.normal(1.8, 0.3),
            np.random.normal(2.2, 0.3)
        ]
        # Tumor samples - showing consistent changes within groups
        data[f'tumor_{i}'] = [
            # Sia group - increased in tumor
            np.random.normal(30.0, 3.0),
            np.random.normal(28.0, 3.0),
            np.random.normal(32.0, 3.0),
            # Fuc group - decreased in tumor
            np.random.normal(5.0, 1.0),
            np.random.normal(6.0, 1.0),
            np.random.normal(5.5, 1.0),
            # SiaFuc group - slight increase
            np.random.normal(35.0, 3.0),
            np.random.normal(37.0, 3.0),
            np.random.normal(33.0, 3.0),
            # Rest group - minimal change
            np.random.normal(2.1, 0.3),
            np.random.normal(1.9, 0.3),
            np.random.normal(2.3, 0.3)
        ]
    return pd.DataFrame(data)


def sample_comp_glycomics_data_corr():
    np.random.seed(42)
    data={'glycan':['Neu5Ac(a2-8)Neu5Ac','GlcNAc(b1-4)Man','Gal(b1-4)Neu5Ac',
                    'Man(a1-3)Man','Fuc(a1-3)GlcNAc']}
    base_trends={
        'Neu5Ac(a2-8)Neu5Ac':(1.5,0.8),      # Correlates inversely with Gal(b1-3)GalNAc
        'GlcNAc(b1-4)Man':(18.0,28.0),       # Correlates positively with Neu5Ac(a2-3)Gal(b1-3)GalNAc
        'Gal(b1-4)Neu5Ac':(16.0,6.0),        # Correlates positively with Fuc(a1-2)Gal(b1-3)GalNAc
        'Man(a1-3)Man':(7.0,13.0),           # Correlates inversely with Neu5Ac(a2-6)GalNAc
        'Fuc(a1-3)GlcNAc':(2.5,1.2)          # Correlates positively with Fuc(a1-2)Gal
    }
    for i in range(1,7):
        control_vals=[]
        tumor_vals=[]
        for glycan in data['glycan']:
            control_base,tumor_base=base_trends[glycan]
            # Add coordinated noise to maintain correlations
            noise_factor=np.random.normal(1,0.1)
            if glycan in ['Neu5Ac(a2-8)Neu5Ac','Man(a1-3)Man']:
                # Inverse correlations
                control_vals.append(control_base*noise_factor+np.random.normal(0,control_base*0.05))
                tumor_vals.append(tumor_base/noise_factor+np.random.normal(0,tumor_base*0.05))
            else:
                # Positive correlations
                control_vals.append(control_base*noise_factor+np.random.normal(0,control_base*0.05))
                tumor_vals.append(tumor_base*noise_factor+np.random.normal(0,tumor_base*0.05))
        data[f'control_{i}']=control_vals
        data[f'tumor_{i}']=tumor_vals
    return pd.DataFrame(data)


def test_get_pvals_motifs_missing_label_column():
    df = pd.DataFrame({'glycan': ['Gal(b1-4)GlcNAc', 'Man(a1-6)Man'], 'target': [1.0, 2.0]})
    with pytest.raises(ValueError):
        get_pvals_motifs(df, label_col_name='not_a_column')
    with pytest.raises(ValueError, match = 'no measured value'):  # was a ZeroDivisionError
        get_pvals_motifs(df.assign(target = np.nan))


def test_get_pvals_motifs_wide():
    import tracemalloc
    glycans = glycomics_data_loader.human_gastric_O_PMID28461410.iloc[:, 0].drop_duplicates().tolist()[:120]
    rng = np.random.default_rng(0)
    # a wide table gives what its glycan-sample pairs give as rows, with unmeasured pairs left out
    vals = np.where(rng.random((120, 8)) < 0.3, np.nan, rng.normal(1, 2, (120, 8)))
    wide = pd.DataFrame(vals.astype(np.float32), columns = [f's{i}' for i in range(8)])
    wide.insert(0, 'glycan', glycans)
    g, s = np.nonzero(~np.isnan(vals))
    pairs = pd.DataFrame({'glycan': [glycans[i] for i in g], 'target': vals.astype(np.float32)[g, s].astype(float)})
    for kwargs in ({}, {'moderate_variance': False}):
        a, b = [x.set_index('motif') for x in (get_pvals_motifs(wide, multiple_samples = True, **kwargs), get_pvals_motifs(pairs, **kwargs))]
        numbers = a.select_dtypes('number').columns
        assert set(a.index) == set(b.index) and np.allclose(a[numbers], b.loc[a.index, numbers], rtol = 1e-6, atol = 1e-9, equal_nan = True)
    # its motif counts were expanded to every pair at once, 7 GB for all of glycan_binding: 8 full copies, where 1.7 are enough
    wide = pd.concat([wide[['glycan']], pd.DataFrame(rng.normal(1, 2, (120, 1000)), columns = [f's{i}' for i in range(1000)])], axis = 1)
    tracemalloc.start()
    try:
        out = get_pvals_motifs(wide, multiple_samples = True)
        assert tracemalloc.get_traced_memory()[1] < 3 * 120 * 1000 * len(out) * 8
    finally:
        tracemalloc.stop()


def test_get_pvals_motifs_counts():
    cores = ["GlcNAc(b1-2)Man(a1-3)[Man(a1-6)]Man(b1-4)GlcNAc(b1-4)GlcNAc",
             "Gal(b1-4)GlcNAc(b1-2)Man(a1-3)[Man(a1-6)]Man(b1-4)GlcNAc(b1-4)GlcNAc",
             "Gal(b1-4)GlcNAc(b1-2)Man(a1-3)[Gal(b1-4)GlcNAc(b1-2)Man(a1-6)]Man(b1-4)GlcNAc(b1-4)GlcNAc",
             "Man(a1-2)Man(a1-3)[Man(a1-6)]Man(b1-4)GlcNAc(b1-4)GlcNAc",
             "Man(a1-3)[Man(a1-6)]Man(b1-4)GlcNAc(b1-4)GlcNAc",
             "GalNAc(b1-4)GlcNAc(b1-2)Man(a1-3)[Man(a1-6)]Man(b1-4)GlcNAc(b1-4)GlcNAc",
             "Gal(b1-3)GlcNAc(b1-2)Man(a1-3)[Man(a1-6)]Man(b1-4)GlcNAc(b1-4)GlcNAc",
             "Gal(b1-4)GlcNAc(b1-6)[Gal(b1-3)]GalNAc",
             "Gal(b1-3)GalNAc",
             "GlcNAc(b1-6)[Gal(b1-3)]GalNAc",
             "Gal(b1-4)GlcNAc(b1-3)Gal(b1-4)Glc",
             "Gal(b1-3)GlcNAc(b1-3)Gal(b1-4)Glc"]
    decor = ["", "Fuc(a1-2)", "Neu5Ac(a2-3)", "Neu5Ac(a2-6)"]
    glycans = [d + c for c in cores for d in decor] + [c.replace("GlcNAc(b1-4)GlcNAc", "GlcNAc(b1-4)[Fuc(a1-6)]GlcNAc") for c in cores for _ in range(2)]
    glycans = list(dict.fromkeys(glycans))
    # values that say nothing about the glycans enrich no motif
    for seed in range(2):
        noise = np.random.default_rng(seed).normal(0, 1, len(glycans))
        out = get_pvals_motifs(pd.DataFrame({'glycan': glycans, 'binding': noise}), 'binding', feature_set = ['known'])
        assert out['significant'].sum() <= 2, f"{int(out['significant'].sum())} of {len(out)} motifs enriched in noise, top {out['motif'].iloc[0]}"
    # values that follow core fucosylation enrich the motif that marks it, and the motifs every N-glycan carries stay out of it
    vals = 3 * np.array(['Fuc(a1-6)' in g for g in glycans], dtype = float) + np.random.default_rng(0).normal(0, 0.3, len(glycans))
    out = get_pvals_motifs(pd.DataFrame({'glycan': glycans, 'binding': vals}), 'binding', feature_set = ['known'])
    assert out['motif'].iloc[0] == 'core_fucose' and out['significant'].iloc[0]
    assert not out[out['motif'].isin(['Chitobiose', 'Trimannosylcore'])]['significant'].any()


def test_get_differential_expression():
    df = sample_comp_glycomics_data()
    df_grouped = sample_grouped_BH_data()
    group1 = [k for k in df.columns if 'control' in k]
    group2 = [k for k in df.columns if 'tumor' in k]
    # Test basic functionality
    results = get_differential_expression(df, group1, group2, impute=False)
    assert isinstance(results, pd.DataFrame)
    assert 'Glycan' in results.columns
    assert 'p-val' in results.columns
    assert 'Effect size' in results.columns
    assert 'corr p-val' in results.columns
    assert 'significant' in results.columns
    # A NaN anywhere in these columns means a statistic silently failed to compute, which is how a missingness bug hides; an exact 0 means an infinite statistic from a constant slice, not evidence
    assert results[
        ['Mean abundance', 'Log2FC', 'p-val', 'corr p-val', 'corr Levene p-val', 'Effect size']].notna().all().all()
    assert ((results['p-val'] > 0) & (results['p-val'] <= 1)).all() and (
                (results['corr Levene p-val'] > 0) & (results['corr Levene p-val'] <= 1)).all()
    assert np.isfinite(results['Effect size']).all()
    group1_int = [df.columns.tolist().index(k) for k in group1]
    group2_int = [df.columns.tolist().index(k) for k in group2]
    results = get_differential_expression(df, group1_int, group2_int, impute=False)
    results = get_differential_expression(df, group1, group2, impute = False, transform = "ALR")
    # Dataset name and provenance ride along so plots and downstream calls can identify what they are showing
    tagged = get_differential_expression(glycomics_data_loader.human_gastric_O_PMC5762837)
    assert tagged.attrs['dataset'] == 'human_gastric_O_PMC5762837' and tagged.attrs['provenance']['doi']
    # At least some results should be significant
    assert any(results['significant'])
    # Effect sizes should be reasonable
    assert any(abs(x) > 0. for x in results['Effect size'])
    assert any(results['significant'])  # Should find some significant results
    # Test with motifs
    results_motifs = get_differential_expression(df, group1, group2, motifs=True, impute=False)
    assert isinstance(results_motifs, pd.DataFrame)
    assert len(results_motifs) > 0
    results = get_differential_expression(df, group1, group2, motifs=False, impute=False,
                                                 monte_carlo=True)
    # use correlated data so create_correlation_network yields clusters with len > 1
    df_corr = sample_comp_glycomics_data_corr()
    g1_corr = [k for k in df_corr.columns if 'control' in k]
    g2_corr = [k for k in df_corr.columns if 'tumor' in k]
    results = get_differential_expression(df_corr, g1_corr, g2_corr, motifs = False, impute = False,
                                          sets = True)
    assert isinstance(results, pd.DataFrame)
    results = get_differential_expression(df_corr, g1_corr, g2_corr, motifs = False, impute = False,
                                          sets = True, effect_size_variance = True)
    assert isinstance(results, pd.DataFrame)
    with patch('builtins.print') as mock_print:  # an empty result now says why
        get_differential_expression(df_corr, group1 = g1_corr, group2 = g2_corr, impute = False, sets = True, set_thresh = 1.01)
    assert any('No set of two or more glycans' in str(c) for c in mock_print.call_args_list)
    results = get_differential_expression(df_grouped, [k for k in df_grouped.columns if 'control' in k],
                                          [k for k in df_grouped.columns if 'tumor' in k], motifs=False, impute=False,
                                                 grouped_BH=True)
    results = get_differential_expression(df, group1, group2, motifs=False, impute=False,
                                                 effect_size_variance=True)
    # Test with paired samples
    results_paired = get_differential_expression(df, group1, group2,
                                                 paired = True, impute = False)
    assert isinstance(results_paired, pd.DataFrame)
    with pytest.raises(ValueError, match = "same size"):
        get_differential_expression(df, group1 = group1, group2 = group2[:-1], paired = True, impute = False)
    with pytest.raises(ValueError, match = "at least two samples"):  # every p-value was NaN, so the result came back empty
        get_differential_expression(df, group1 = group1[:1], group2 = group2, impute = False)
    with pytest.raises(ValueError, match = "group2 has to be given"):
        get_differential_expression(df, group1 = group1, group2 = [], impute = False)
    with pytest.raises(ValueError, match = "in both group1 and group2"):
        get_differential_expression(df, group1 = group1, group2 = group1[:2] + group2, impute = False)
    for func in (get_differential_expression, get_roc):  # the ALR reference search paired the groups first and raised a broadcasting error
        with pytest.raises(ValueError, match = "same size"):
            func(df, group1 = group1, group2 = group2[:-1], paired = True, impute = False, transform = 'ALR')
    unmoderated = get_differential_expression(df, group1, group2, impute = False, moderate_variance = False)  # plain Welch's t-tests
    assert unmoderated['p-val'].between(0, 1).all() and not np.allclose(unmoderated['p-val'], get_differential_expression(df, group1, group2, impute = False)['p-val'])
    # Glycans held in the index (after set_index) are the same table; the first sample used to be taken for the glycans and the call crashed
    indexed = df.set_index(df.columns[0])
    assert get_differential_expression(indexed, group1 = group1, group2 = group2, impute = False, random_state = 0).equals(get_differential_expression(df, group1 = group1, group2 = group2, impute = False, random_state = 0))
    assert get_jtk(indexed, timepoints = 2, interval = 12, random_state = 0).equals(get_jtk(df, timepoints = 2, interval = 12, random_state = 0))
    # Covariates: five glycans 4 log2 lower in six non-secretor-like samples (three per group), one of them 1 log2 higher in group 2. Bundled, the covariate
    # inflates the within-group variance (p 0.06); fit as group plus covariate, the group effect stands out, with the same log2FC on this balanced design
    rng = np.random.default_rng(0)
    glycans_c, samples_c = [f'Hex{i + 3}HexNAc{2 + i % 3}' for i in range(30)], [f's{i}' for i in range(24)]
    non = np.isin(np.arange(24), [0, 1, 2, 12, 13, 14])
    X = 2 ** (rng.normal(4, 0.4, (30, 1)) + rng.normal(0, 0.4, (30, 24)))
    X[:5, non] /= 16
    X[0, 12:] *= 2
    df_c = pd.DataFrame(X, columns = samples_c)
    df_c.insert(0, 'glycan', glycans_c)
    g1_c, g2_c, cov = samples_c[:12], samples_c[12:], pd.Series(np.where(non, 'non', 'sec'), index = samples_c)
    plain = get_differential_expression(df_c, group1 = g1_c, group2 = g2_c, impute = False, random_state = 0).set_index('Glycan')
    adjusted = get_differential_expression(df_c, group1 = g1_c, group2 = g2_c, impute = False, random_state = 0, covariates = cov).set_index('Glycan')
    assert not plain['significant'].any() and adjusted.index[adjusted['significant']].tolist() == [glycans_c[0]] and adjusted.loc[glycans_c[0], 'p-val'] < 1e-6
    assert np.isclose(adjusted.loc[glycans_c[0], 'Log2FC'], plain.loc[glycans_c[0], 'Log2FC'])
    assert adjusted.equals(get_differential_expression(df_c, group1 = g1_c, group2 = g2_c, impute = False, random_state = 0, covariates = cov.to_dict()).set_index('Glycan'))
    for bad, msg in ((pd.Series(['a'] * 12 + ['b'] * 12, index = samples_c), 'confounded'), (cov.iloc[:-1], 'no value for samples')):
        with pytest.raises(ValueError, match = msg):
            get_differential_expression(df_c, group1 = g1_c, group2 = g2_c, impute = False, covariates = bad)
    with pytest.raises(ValueError, match = "paired"):
        get_differential_expression(df_c, group1 = g1_c, group2 = g2_c, impute = False, covariates = cov, paired = True)
    # The fit itself: a numeric covariate with more than two values is one standardized slope, each feature's group effect is the least-squares one over its
    # measured samples (an unmeasured cell gets a solve of its own), and a feature with a group left unmeasured has no model
    from glycowork.glycan_data.stats import _covariate_fit
    rng = np.random.default_rng(3)
    samples_f, groups_f = [f's{i}' for i in range(10)], [0] * 5 + [1] * 5
    age = pd.Series(rng.normal(50, 10, 10), index = samples_f)
    X_f = rng.normal(0, 1, (3, 10))
    X_f[1, 2], X_f[2, :5] = np.nan, np.nan
    adj, ssr, dfr, _, cvar, p = _covariate_fit(X_f, groups_f, pd.DataFrame({'age': age}), samples_f)
    assert p == 1 and np.isnan(adj[2]).all() and np.isnan(ssr[2]) and dfr[:2].tolist() == [7, 6]
    for i in (0, 1):
        m = np.isfinite(X_f[i])
        D = np.column_stack([np.ones(m.sum()), np.array(groups_f)[m], age.to_numpy()[m]])
        beta, res = np.linalg.lstsq(D, X_f[i][m], rcond = None)[:2]
        n1 = m[:5].sum()
        assert np.isclose(ssr[i], res[0]) and np.isclose(adj[i][m][n1:].mean() - adj[i][m][:n1].mean(), beta[1]) and np.isclose(cvar[i], np.linalg.inv(D.T @ D)[1, 1])
    assert np.allclose(_covariate_fit(X_f[1:2], groups_f, age.to_dict(), samples_f)[0][0], adj[1], equal_nan = True)  # no feature measured everywhere: each one solved on its own
    with pytest.raises(ValueError, match = "missing values"):
        _covariate_fit(X_f, groups_f, age.where(age.index != 's3'), samples_f)
    # Motifs: the residual and redistribution tests of the decomposition go through the same model; a covariate that adds no column leaves every test as without it
    skin = glycomics_data_loader.human_skin_O_PMC5871710_BCC
    samples_s = skin.columns[1:].tolist()
    plain = get_differential_expression(skin, motifs = True, random_state = 0, paired = False).set_index('Glycan')
    const = get_differential_expression(skin, motifs = True, random_state = 0, paired = False, covariates = pd.Series('x', index = samples_s)).set_index('Glycan')
    assert np.allclose(const.loc[plain.index, ['p-val', 'Redistribution p-val']], plain[['p-val', 'Redistribution p-val']], equal_nan = True)
    cov_s = pd.DataFrame({'status': rng.choice(['a', 'b'], len(samples_s)), 'age': rng.normal(50, 10, len(samples_s))}, index = samples_s)
    adjusted = get_differential_expression(skin, motifs = True, random_state = 0, paired = False, covariates = cov_s)
    decomposed = adjusted['Residual p-val'].notna()
    assert decomposed.any() and adjusted.loc[decomposed, ['Residual p-val', 'Redistribution p-val']].stack().between(0, 1).all()
    with pytest.raises(ValueError, match = 'more than once'):
        _covariate_fit(np.ones((4, 8)), [0] * 4 + [1] * 4, pd.Series(range(9), index = list('abcdefgh') + ['a']), list('abcdefgh'))
    # Interaction: the difference in differences of a 2 x 2 design is the A:B coefficient of the two-factor linear model (unmoderated, without scale uncertainty), and
    # its paired form the pooled t-test of the paired changes; a glycan up 4-fold in the fourth group alone is the call
    from scipy.special import stdtr
    from scipy.stats import ttest_ind
    rng = np.random.default_rng(5)
    glycans_i, samples_i = [f'Hex{i + 3}HexNAc{2 + i % 3}' for i in range(20)], [f's{i}' for i in range(24)]
    X_i = 2 ** rng.normal(4, 0.5, (20, 24))
    X_i[0, 18:] *= 4
    df_i = pd.DataFrame(X_i, columns = samples_i)
    df_i.insert(0, 'glycan', glycans_i)
    q = [samples_i[i:i + 6] for i in range(0, 24, 6)]
    kw = dict(impute = False, moderate_variance = False, gamma = 0)
    res = get_differential_expression(df_i, group1 = q[0], group2 = q[1], interaction = (q[2], q[3]), **kw).set_index('Glycan')
    clr = preprocess_data(df_i, group1 = [1] * 6 + [2] * 6 + [3] * 6 + [4] * 6, group2 = [], experiment = 'anova', impute = False, gamma = 0)[0]
    a_i, b_i = np.tile(np.repeat([0.0, 1.0], 6), 2), np.repeat([0.0, 1.0], 12)
    D = np.column_stack([np.ones(24), a_i, b_i, a_i * b_i])
    for g in glycans_i[:5]:
        beta, ssr = np.linalg.lstsq(D, clr.loc[g].to_numpy(), rcond = None)[:2]
        se = np.sqrt(ssr[0] / 20 * np.linalg.inv(D.T @ D)[3, 3])
        assert np.isclose(res.loc[g, 'Log2FC'], beta[3]) and np.isclose(res.loc[g, 'p-val'], 2 * stdtr(20, -abs(beta[3] / se)))
    assert res.index[res['significant']].tolist() == [glycans_i[0]] and res.loc[glycans_i[0], 'Log2FC'] > 1.5 and res.attrs['test'] == 't-test of the interaction'
    paired_i = get_differential_expression(df_i, group1 = q[0], group2 = q[1], interaction = (q[2], q[3]), paired = True, **kw).set_index('Glycan')
    assert np.allclose(paired_i.loc[clr.index, 'p-val'], ttest_ind(clr[q[3]].to_numpy() - clr[q[2]].to_numpy(), clr[q[1]].to_numpy() - clr[q[0]].to_numpy(), axis = 1).pvalue)
    # a glycan lost in the fourth group alone is tested with its non-detections censored below each sample's lowest detected value (tests of detection alone fit three
    # detected cells and an empty one by the additive model and never call it), and held to the detection test within its group and level, 2 / C(12, 6) for 6 of 6
    # against 0 of 6; its effect size is the difference in differences of Cohen's h
    from math import comb
    lost = df_i.copy()
    lost.loc[1, samples_i] *= 8
    lost.loc[1, q[3]] = 0
    res = get_differential_expression(lost, group1 = q[0], group2 = q[1], interaction = (q[2], q[3])).set_index('Glycan')
    assert np.isclose(res.loc[glycans_i[1], 'p-val'], 2 / comb(12, 6)) and res.loc[glycans_i[1], 'significant'] and np.isclose(res.loc[glycans_i[1], 'Effect size'], -np.pi)
    # Motifs: the same holds for the residual and redistribution tests. Paired changes are the unpaired model with an indicator per patient (the redistribution up to the ridge of
    # Hotelling's T2), a motif every glycan has is not tested, and a parent whose own context a whole group lacks, or whose measured samples
    # cannot tell a covariate from the groups, is tested on its other contexts
    patients = skin.columns[1:].tolist()
    q_s = [patients[:20:2], patients[1:20:2], patients[20::2], patients[21::2]]
    order_s, kw = sum(q_s, []), dict(group1 = q_s[0], group2 = q_s[1], interaction = (q_s[2], q_s[3]), motifs = True, moderate_variance = False, gamma = 0, random_state = 0)
    indicators = pd.DataFrame({f'{level}_{k}': [float(i // 20 == level and i % 10 == k) for i in range(40)] for level in (0, 1) for k in range(9)}, index = order_s)
    changes, within = [get_differential_expression(skin, **kw, **extra).set_index('Glycan') for extra in (dict(paired = True), dict(paired = False, covariates = indicators))]
    within = within.loc[changes.index]
    assert changes['Residual p-val'].notna().any() and np.allclose(changes[['Log2FC', 'p-val', 'Residual p-val']], within[['Log2FC', 'p-val', 'Residual p-val']], equal_nan = True)
    assert changes['Redistribution p-val'].notna().any() and np.allclose(changes['Redistribution p-val'], within['Redistribution p-val'], rtol = 1e-3, equal_nan = True)
    cored = skin.iloc[:4].copy()
    cored['glycan'] = ['Neu5Ac(a2-3)Gal(b1-4)GlcNAc(b1-2)Man(a1-3)[Man(a1-6)]Man(b1-4)GlcNAc(b1-4)GlcNAc', 'Man(a1-3)[Man(a1-6)]Man(b1-4)GlcNAc(b1-4)GlcNAc',
                       'Gal(b1-4)GlcNAc(b1-2)Man(a1-3)[Man(a1-6)]Man(b1-4)GlcNAc(b1-4)GlcNAc', 'Man(a1-2)Man(a1-3)[Man(a1-6)]Man(b1-4)GlcNAc(b1-4)GlcNAc']
    assert get_differential_expression(cored, **kw, paired = False).set_index('Glycan').loc['Trimannosylcore', 'p-val'] == 1
    gone = skin.copy()
    gone.loc[gone['glycan'] == 'Neu5Ac(a2-3)Gal(b1-3)[Gal(b1-4)GlcNAc6S(b1-6)]GalNAc', q_s[3]] = 0
    res = get_differential_expression(gone, **kw, paired = False).set_index('Glycan')
    assert np.isfinite(changes.loc['Gal', 'Residual p-val']) and np.isnan(res.loc['Gal', 'Residual p-val']) and 0 < res.loc['Gal', 'Redistribution p-val'] <= 1
    status, late = np.tile(np.repeat([0.0, 1.0], 10), 2), np.arange(40) % 10 > 4
    gone.loc[:, order_s] = skin[order_s].to_numpy()
    gone.loc[gone['glycan'] == 'Neu5Ac(a2-3)Gal(b1-3)[Gal(b1-4)GlcNAc6S(b1-6)]GalNAc', np.array(order_s)[late]] = 0
    res = get_differential_expression(gone, **kw, paired = False, impute = False, covariates = pd.Series(np.where(late, 1 - status, status), index = order_s)).set_index('Glycan')
    assert 0 < res.loc['Gal', 'Redistribution p-val'] <= 1
    for bad, msg in ((dict(interaction = (q[2], q[3]), sets = True), 'sets'), (dict(interaction = (q[2], q[3]), monte_carlo = True), 'monte_carlo'), (dict(interaction = q[2]), 'second pair'),
                     (dict(interaction = (q[2], ['x', 'y'])), 'not in the input'), (dict(interaction = (q[2], q[3][:1])), 'at least two'), (dict(interaction = (q[2], q[3][:4]), paired = True), 'same size'),
                     (dict(interaction = (q[2], q[0][:3])), 'more than one'), (dict(interaction = (q[2], q[3]), custom_scale = 2.0), 'custom_scale')):
        with pytest.raises(ValueError, match = msg):
            get_differential_expression(df_i, group1 = q[0], group2 = q[1], impute = False, **bad)
    # Monte Carlo samples the CLR: motifs get their instances too (both crashed in the reshape), explicit ALR and sets are refused
    mc = pd.DataFrame(2 ** np.random.default_rng(0).normal(3, 0.3, (6, 8)), columns = [f's{i}' for i in range(8)])
    mc.insert(0, 'glycan', ['Neu5Ac(a2-3)Gal(b1-4)GlcNAc(b1-2)Man(a1-3)[Man(a1-6)]Man(b1-4)GlcNAc(b1-4)GlcNAc', 'Man(a1-3)[Man(a1-6)]Man(b1-4)GlcNAc(b1-4)GlcNAc', 'Fuc(a1-2)Gal(b1-3)GalNAc',
                            'Gal(b1-3)GalNAc', 'Neu5Ac(a2-3)Gal(b1-3)GalNAc', 'Gal(b1-4)GlcNAc(b1-2)Man(a1-3)[Man(a1-6)]Man(b1-4)GlcNAc(b1-4)GlcNAc'])
    g1_mc, g2_mc = [f's{i}' for i in range(4)], [f's{i}' for i in range(4, 8)]
    assert get_differential_expression(mc, group1 = g1_mc, group2 = g2_mc, monte_carlo = True, motifs = True, random_state = 0)['p-val'].between(0, 1).all()
    for kw, msg in ((dict(transform = 'ALR'), "transform = 'CLR'"), (dict(sets = True), 'sets')):
        with pytest.raises(ValueError, match = msg):
            get_differential_expression(mc, group1 = g1_mc, group2 = g2_mc, monte_carlo = True, **kw)
    # a glycan absent from a whole group is tested on its detection and no longer shifts the others (by -1.2 log2 here)
    plain = get_differential_expression(mc, group1 = g1_mc, group2 = g2_mc, monte_carlo = True, random_state = 0).set_index('Glycan')
    mc.loc[0, g1_mc] = 0
    gone = get_differential_expression(mc, group1 = g1_mc, group2 = g2_mc, monte_carlo = True, random_state = 0).set_index('Glycan')
    assert gone.loc[mc.glycan[0], 'p-val'] < 0.05 and np.isclose(gone.loc[mc.glycan[0], 'Effect size'], np.pi) and gone['Log2FC'].abs().max() < 40
    assert (gone['Log2FC'] - plain['Log2FC']).drop(mc.glycan[0]).abs().max() < 0.3


def test_get_differential_expression_monte_carlo_glycoproteomics():
    df = pd.DataFrame({'glycan': ['Gal(b1-4)GlcNAc'], 'a': [1.0], 'b': [2.0]})
    with pytest.raises(ValueError):
        get_differential_expression(df, group1=['a'], group2=['b'], glycoproteomics=True, monte_carlo=True)


def test_linear_model_core():
    # Contrasts of the cell means hold every design the comparisons use: the default sums of squares of the groups and of the 2 x 2 interaction, one contrast
    # as Student's t, pairs as subjects among the covariates as the paired t, and every group against the first as the one-way ANOVA
    from scipy.special import stdtr, fdtrc
    from scipy.stats import ttest_ind, ttest_rel, f_oneway
    from glycowork.glycan_data.stats import _covariate_fit, _moderated_test, moderated_variance
    rng = np.random.default_rng(11)
    X = rng.normal(0, 1, (6, 16))
    X[3, 2] = np.nan
    samples = [f's{i}' for i in range(16)]
    g2, g3, fac = [0] * 8 + [1] * 8, [0] * 5 + [1] * 5 + [2] * 6, [0, 1] * 8
    age = pd.Series(rng.normal(50, 10, 16), index = samples)
    for groups, factor, C in ((g2, None, [[-1, 1]]), (g3, None, [[-1, 1, 0], [-1, 0, 1]]), (g2, fac, [[1, -1, -1, 1]])):
        for cov in (None, age):
            _, ssr, dfr, ssb, cvar, _ = _covariate_fit(X, groups, cov, samples, factor = factor)
            _, ssr_c, dfr_c, ssb_c, cvar_c, _ = _covariate_fit(X, groups, cov, samples, factor = factor, contrast = C)
            assert np.allclose(ssb_c, ssb) and np.array_equal(ssr_c, ssr) and np.array_equal(dfr_c, dfr) and np.allclose(cvar_c, cvar, equal_nan = True)
    _, ssr, dfr, ssb, _, _ = _covariate_fit(X[:1], g2, None, samples, contrast = [[-1, 1]])
    assert np.isclose(ssb[0] / (ssr[0] / dfr[0]), ttest_ind(X[0, 8:], X[0, :8])[0] ** 2)
    _, ssr, dfr, ssb, _, _ = _covariate_fit(X[:1], g2, pd.Series([f'p{i % 8}' for i in range(16)], index = samples), samples, contrast = [[-1, 1]])
    assert dfr[0] == 7 and np.isclose(ssb[0] / (ssr[0] / dfr[0]), ttest_rel(X[0, 8:], X[0, :8])[0] ** 2)
    _, ssr, dfr, ssb, _, _ = _covariate_fit(X[:1], g3, None, samples, contrast = [[-1, 1, 0], [-1, 0, 1]])
    assert np.isclose(ssb[0] / 2 / (ssr[0] / dfr[0]), f_oneway(X[0, :5], X[0, 5:10], X[0, 10:])[0])
    with pytest.raises(ValueError, match = 'one column per cell'):
        _covariate_fit(X, g2, None, samples, contrast = [[1, -1, 0]])
    with pytest.raises(ValueError, match = 'linearly independent'):
        _covariate_fit(X, g3, None, samples, contrast = [[-1, 1, 0], [2, -2, 0]])
    # The shared test: unmoderated the t (or F) of its terms, moderated with the posterior variances and df, a feature the model cannot fit left out of the
    # moderation, and a lone feature not moderated toward a prior made of itself
    s2, dfr, est = rng.gamma(4, 0.25, 30), np.full(30, 6.0), rng.normal(0, 1, 30)
    p, t, _ = _moderated_test(s2, dfr, est = est, var = 0.5, moderate = False)
    assert np.allclose(t, est / np.sqrt(s2 * 0.5)) and np.allclose(p, 2 * stdtr(6, -np.abs(t)))
    s2_m, dfp = moderated_variance(s2, df_resid = dfr)
    assert np.allclose(_moderated_test(s2, dfr, est = est, var = 0.5)[0], 2 * stdtr(dfp, -np.abs(est / np.sqrt(s2_m * 0.5))))
    s2[3] = np.nan
    p = _moderated_test(s2, dfr, est = est, var = 0.5)[0]
    assert np.isnan(p[3]) and np.isfinite(np.delete(p, 3)).all()
    assert np.isclose(_moderated_test(s2[:1], 6.0, est = est[:1], var = 0.5)[0][0], 2 * stdtr(6, -abs(est[0]) / np.sqrt(s2[0] * 0.5)))
    p, F, _ = _moderated_test(s2[4:], 6.0, ssh = 3 * s2[4:], q = 2, moderate = False)
    assert np.allclose(F, 1.5) and np.allclose(p, fdtrc(2, 6, 1.5))


def test_absent_in_a_group_stays_out_of_the_reference():
    # Replicates of one condition: every glycan detected everywhere is the same in both groups, while three glycans are missing from every sample of
    # group 2 (one of them seen in a single sample of group 1). Their floors used to enter each sample's log-ratio reference and shift group 2 as a whole
    rng = np.random.default_rng(0)
    glycans = ['Gal(b1-3)GalNAc', 'Neu5Ac(a2-3)Gal(b1-3)GalNAc', 'Neu5Ac(a2-3)Gal(b1-3)[Neu5Ac(a2-6)]GalNAc', 'Fuc(a1-2)Gal(b1-3)GalNAc',
               'GlcNAc(b1-6)[Gal(b1-3)]GalNAc', 'Gal(b1-4)GlcNAc(b1-6)[Gal(b1-3)]GalNAc', 'Neu5Ac(a2-6)GalNAc', 'GalNAc(a1-3)[Fuc(a1-2)]Gal(b1-3)GalNAc',
               'Gal(b1-3)[Neu5Ac(a2-6)]GalNAc', 'Fuc(a1-2)Gal(b1-3)[Gal(b1-4)GlcNAc(b1-6)]GalNAc', 'Neu5Ac(a2-3)Gal(b1-4)GlcNAc(b1-6)[Gal(b1-3)]GalNAc',
               'Neu5Ac(a2-3)Gal(b1-3)[Gal(b1-4)GlcNAc(b1-6)]GalNAc']
    X = rng.lognormal(2, 0.5, (len(glycans), 1)) * rng.lognormal(0, 0.1, (len(glycans), 6))
    X[-3:, 3:] = 0
    X[-1, 1:3] = 0
    df = pd.DataFrame(X, columns = [f's{k}' for k in range(6)])
    df.insert(0, 'glycan', glycans)
    g1, g2 = ['s0', 's1', 's2'], ['s3', 's4', 's5']
    for kwargs in ({}, {'transform': 'ALR'}, {'motifs': True}, {'impute': False}):
        res = get_differential_expression(df, group1 = g1, group2 = g2, random_state = 0, **kwargs).set_index('Glycan')
        if not kwargs.get('motifs'):
            # (ALR leaves its reference glycan out)
            assert not res.loc[res.index.intersection(glycans[:-3]), 'significant'].any(), kwargs
            # the absent glycans are tested on detection: 3/3 against 0/3, and 1/3 against 0/3
            assert np.isclose(res.loc[glycans[-2], 'p-val'], 0.1) and np.isclose(res.loc[glycans[-1], 'p-val'], 1.0)
            assert (res.loc[glycans[-3:], 'corr Levene p-val'] == 1).all() and (res.loc[glycans[-3:], 'Equivalence p-val'] == 1).all()
            # their effect size is Cohen's h of the detection rates (Cohen's d of a floor ran into the hundreds)
            assert np.allclose(res.loc[glycans[-3:], 'Effect size'], [-np.pi, -np.pi, -2 * np.arcsin(np.sqrt(1 / 3))])
    # Replicates again, with an A and a B antigen glycan seen in one sample each, one per group: the floor of one group counted 0 in the motif sums
    # next to imputations of the same glycan in the other group, so H type 3, which they share with a glycan measured everywhere, was called (p 1.5e-5)
    glycans_ab = glycans[:7] + [glycans[8], glycans[10], glycans[7], 'Gal(a1-3)[Fuc(a1-2)]Gal(b1-3)GalNAc']
    rng_ab = np.random.default_rng(0)
    X_ab = rng_ab.lognormal(2, 0.5, (len(glycans_ab), 1)) * rng_ab.lognormal(0, 0.1, (len(glycans_ab), 6))
    X_ab[-2:] = 0
    X_ab[-2, 0], X_ab[-1, 3] = 8.0, 0.5
    df_ab = pd.DataFrame(X_ab, columns = [f's{k}' for k in range(6)])
    df_ab.insert(0, 'glycan', glycans_ab)
    assert not get_differential_expression(df_ab, group1 = g1, group2 = g2, motifs = True, random_state = 0)['significant'].any()
    # paired: the exact McNemar test on the discordant pairs
    res = get_differential_expression(df, group1 = g1, group2 = g2, paired = True, random_state = 0).set_index('Glycan')
    assert np.isclose(res.loc[glycans[-2], 'p-val'], 0.25) and not res.loc[glycans[:-3], 'significant'].any()
    # three groups: detection by a 2 x k Fisher test, and pairwise detection tests as its post-hoc
    df3 = pd.concat([df, df[g2].set_axis(['s6', 's7', 's8'], axis = 1)], axis = 1)
    anova, posthoc = get_glycanova(df3, groups = [1] * 3 + [2] * 3 + [3] * 3, random_state = 0)
    anova = anova.set_index('Glycan')
    assert not anova.loc[glycans[:-3], 'significant'].any() and anova.loc[glycans[-3:], 'p-val'].between(0, 1).all()
    assert all(posthoc[g]['lower'].isna().all() for g in glycans[-3:] if g in posthoc) and anova.loc[glycans[-3:], 'Effect size'].between(0, 1).all()
    # with five per group, glycans seen only in group 1 are significant, and their post-hoc is Holm over pairwise Fisher tests (5/5 vs 0/5: p = 2 / C(10, 5))
    # (sample spread 0.3, a realistic biological spread)
    rng5 = np.random.default_rng(0)
    X5 = rng5.lognormal(2, 0.5, (len(glycans), 1)) * rng5.lognormal(0, 0.3, (len(glycans), 15))
    X5[-2:, 5:] = 0
    df5 = pd.DataFrame(X5, columns = [f's{k}' for k in range(15)])
    df5.insert(0, 'glycan', glycans)
    anova5, posthoc5 = get_glycanova(df5, groups = [1] * 5 + [2] * 5 + [3] * 5, random_state = 0)
    assert anova5.set_index('Glycan').loc[glycans[-2:], 'significant'].all()
    for g in glycans[-2:]:
        assert np.allclose(posthoc5[g]['p-adj'], [3 * 2 / 252, 3 * 2 / 252, 1]) and posthoc5[g]['reject'].tolist() == [True, True, False] and posthoc5[g]['upper'].isna().all()
    # a glycan listed twice, one copy undetected in group 2: the floored copy is dropped and the measured one tested as if it stood alone
    g5_1, g5_2 = [f's{k}' for k in range(5)], [f's{k}' for k in range(5, 10)]
    single = get_differential_expression(df5.iloc[:-2], group1 = g5_1, group2 = g5_2, random_state = 0).set_index('Glycan')
    twice = get_differential_expression(pd.concat([df5.iloc[:-2], df5.iloc[[0]].assign(**{s: 0.0 for s in g5_2})], ignore_index = True), group1 = g5_1, group2 = g5_2, random_state = 0).set_index('Glycan')
    assert not twice.index.duplicated().any() and np.allclose(twice.loc[single.index, ['Log2FC', 'p-val', 'Effect size']], single[['Log2FC', 'p-val', 'Effect size']], rtol = 1e-6)
    p, h = detection_test(np.array([[1, 1, 1, 0, 0, 0], [1, 0, 0, 1, 0, 0]], bool), [[0, 1, 2], [3, 4, 5]])
    assert np.allclose(p, [0.1, 1.0]) and np.allclose(h, [-np.pi, 0])
    three = detection_test(np.array([[1, 1, 1, 0, 0, 0, 0, 0, 0]], bool), [[0, 1, 2], [3, 4, 5], [6, 7, 8]], random_state = 1)[0]
    assert np.allclose(three, 3 / 84, atol = 0.003) and three == detection_test(np.array([[1, 1, 1, 0, 0, 0, 0, 0, 0]], bool), [[0, 1, 2], [3, 4, 5], [6, 7, 8]], random_state = 2)[0]


def test_implied_by_containment():
    import networkx as nx
    from glycowork.glycan_data.stats import implied_by_containment, get_alphaN
    motifs = ['root', 'mid', 'leaf', 'other', 'far']
    dag = nx.DiGraph([('root', 'mid'), ('mid', 'leaf'), ('far', 'other')])
    p = np.array([0.2, 0.3, 0.001, 0.002, 0.2])
    up = np.array([[1.0], [1.0], [1.0], [1.0], [-1.0]])
    one, two = np.array([False, False, True, False, False]), np.array([False, False, True, True, False])
    # what a called motif contains is called with it: root is, mid is above open_p, and far changed the other way
    assert implied_by_containment(p, two, motifs, dag, up).tolist() == [True, False, True, True, False]
    # one call cannot start it, and without a graph nothing is implied
    assert implied_by_containment(p, one, motifs, dag, up).tolist() == one.tolist()
    assert implied_by_containment(p, two, motifs, nx.DiGraph(), up).tolist() == two.tolist()
    # the correction's own corrected p-values stay, so an implied row is significant with a corrected p-value above alpha, for any number of groups
    df = glycomics_data_loader.human_ovarian_O_PMC4468167
    res = get_differential_expression(df, group1 = list(df.group1), group2 = list(df.group2), motifs = True, feature_set = ['exhaustive', 'known'])
    hit = res['significant'] & (res['corr p-val'] >= get_alphaN(len(df.group1) + len(df.group2)))
    assert hit.any() and (res.loc[hit, 'p-val'] <= 0.25).all() and 'Implied by' not in res
    df = glycomics_data_loader.HIV_gagtransfection_N_PMID35112714
    cols = [c for g in df.groups.mapping.values() for c in g]
    res = get_glycanova(df[[df.columns[0]] + cols], groups = [k for k, g in df.groups.mapping.items() for _ in g], motifs = True, posthoc = False, feature_set = ['exhaustive', 'known'])[0]
    hit = res['significant'] & (res['corr p-val'] >= get_alphaN(len(cols)))
    assert hit.any() and (res.loc[hit, 'p-val'] <= 0.25).all()


def test_redistribution_hybrid():
    from scipy.stats import ttest_ind, ttest_rel, f
    from glycowork.glycan_data.stats import context_terms, manova_wilks, _covariate_fit
    from glycowork.motif.analysis import _decomposition_columns
    rng = np.random.default_rng(0)
    parts = np.exp(rng.normal(size = (4, 16)))
    groups = np.array([0] * 8 + [1] * 8)
    samples = [f's{i}' for i in range(16)]
    bal = np.log2(parts[1:] / parts[0])
    # on two groups MANOVA is Hotelling's T2, with covariates too, and balances that do not fit in the smallest group have no test
    assert np.isclose(manova_wilks(bal, groups)[1], hotellings_t2(bal[:, groups == 0].T, bal[:, groups == 1].T)[1])
    cov = pd.Series(rng.normal(size = 16), index = samples)
    adj, _, dfe, _, cc, _ = _covariate_fit(bal, groups, cov, samples)
    res = np.hstack([adj[:, groups == g] - adj[:, groups == g].mean(axis = 1, keepdims = True) for g in (0, 1)])
    dlt = adj[:, groups == 1].mean(axis = 1) - adj[:, groups == 0].mean(axis = 1)
    t2 = dlt @ np.linalg.pinv(cc[0] * ((res @ res.T) / dfe[0] + np.eye(3) * 1e-6)) @ dlt
    assert np.isclose(manova_wilks(bal, groups, covariates = cov, samples = samples)[1], f.sf((dfe[0] - 2) / (3 * dfe[0]) * t2, 3, dfe[0] - 2))
    assert np.isnan(manova_wilks(bal[:, [0, 1, 2, 8, 9, 10]], groups[[0, 1, 2, 8, 9, 10]])[1])
    three = np.array([0] * 6 + [1] * 5 + [2] * 5)
    assert 0 <= manova_wilks(bal, three)[1] <= 1
    rng = np.random.default_rng(1)
    assert all(np.isclose(manova_wilks(np.hstack([a, a[:, ::-1]]), [0] * 8 + [1] * 8)[1], 1) for a in (rng.normal(size = (2, 8)) for _ in range(200)))  # equal means: lambda rounded above 1 and gave NaN
    # with factor, the groups-by-factor interaction: on one balance the univariate interaction F, and no test where a cell has no sample
    two_f = np.array([0, 1] * 8)
    D_add, D_full = np.column_stack([np.ones(16), groups, two_f]).astype(float), ((groups * 2 + two_f)[:, None] == np.arange(4)).astype(float)
    ssr_add, ssr_full = [np.linalg.lstsq(D, bal[0], rcond = None)[1][0] for D in (D_add, D_full)]
    assert np.isclose(manova_wilks(bal[:1], groups, samples = samples, factor = two_f)[0], (ssr_add - ssr_full) / (ssr_full / 12))
    keep = ~((groups == 1) & (two_f == 1))
    assert np.isnan(manova_wilks(bal[:, keep], groups[keep], samples = [s for s, k in zip(samples, keep) if k], factor = two_f[keep])[1])
    # one context per part, free of each sample's scale; two parts are one context, whose F is the t-test on their log-ratio; one part has none
    terms = context_terms(parts, groups)
    assert terms.shape == (4, 5) and np.allclose(terms[:, :4], context_terms(parts * rng.random(16), groups)[:, :4])
    one = context_terms(parts[:2], groups)
    assert len(one) == 1 and len(context_terms(parts[:1], groups)) == 0
    lr = np.log2(parts[0] / parts[1])
    assert np.isclose(f.sf(one[0, 0] / (one[0, 1] / one[0, 2]), one[0, 3], one[0, 2]), ttest_ind(lr[groups == 1], lr[groups == 0]).pvalue)
    pair = context_terms(parts[:2], groups, paired = True)[0]
    assert np.isclose(f.sf(pair[0] / (pair[1] / pair[2]), pair[3], pair[2]), ttest_rel(lr[groups == 1], lr[groups == 0]).pvalue)
    # with factor, each context's interaction: the F of its additive model against one mean per cell, or, paired, the change within pairs compared between factor levels
    inter = context_terms(parts[:2], groups, samples = samples, factor = two_f)[0]
    ssr_add, ssr_full = [np.linalg.lstsq(D, lr, rcond = None)[1][0] for D in (D_add, D_full)]
    assert np.allclose(inter[:4], [ssr_add - ssr_full, ssr_full, 12, 1])
    pair = context_terms(parts[:2], groups, paired = True, samples = samples, factor = two_f)[0]
    change = lr[8:] - lr[:8]
    assert np.isclose(f.sf(pair[0] / (pair[1] / pair[2]), pair[3], pair[2]), ttest_ind(change[two_f[8:] == 1], change[two_f[8:] == 0]).pvalue)
    # a context measured in too few samples keeps its weight without a test, and a rare part weighs little
    gaps = parts.copy()
    gaps[3, 1:8] = np.nan
    assert np.isnan(context_terms(gaps, groups)[:, :4]).all(axis = 1).tolist() == [False, False, False, True] and np.isfinite(context_terms(gaps, groups)[:, 4]).all()
    rare = parts.copy()
    rare[3] *= 1e-3
    assert context_terms(rare, groups)[3, 4] < 0.01 < context_terms(rare, groups)[0, 4]
    # without context terms a parent keeps its test, with only contexts it takes their Simes, with both a strong test or context is not lost, and T2 resting on floored cells with no testable context does not carry a parent
    base = ('', 1.0, 0.0)
    shares = (0.0, 0.0)
    strong = np.array([[100.0, 1.0, 10.0, 1.0, 0.5], [0.0, 1.0, 10.0, 1.0, 0.5]])
    blank = np.array([[np.nan, np.nan, np.nan, np.nan, 1.0]])
    rows = {'a': (*base, 0.0001, *shares), 'b': (*base, np.nan, *shares, strong), 'c': (*base, 0.5, *shares, strong), 'd': (*base, np.nan, *shares), 'f': (*base, 0.0001, *shares, blank)}
    calls = _decomposition_columns(rows, ['a', 'b', 'c', 'd', 'e', 'f'], 0.05)['Redistribution p-val']
    assert 0 < calls[0] < 0.05 and 0 < calls[1] < 0.05 and 0 < calls[2] < 0.05 and np.isnan(calls[3]) and np.isnan(calls[4]) and calls[5] > 0.5
    # through the entry points, the same call gives the same column, on every path
    df = glycomics_data_loader.human_ovarian_O_PMC4468167
    res = get_differential_expression(df, group1 = list(df.group1), group2 = list(df.group2), motifs = True, feature_set = ['exhaustive', 'known'])
    assert res['Redistribution p-val'].notna().any() and res['Redistribution p-val'].dropna().between(0, 1).all()
    df = glycomics_data_loader.HIV_gagtransfection_N_PMID35112714
    cols = [c for g in df.groups.mapping.values() for c in g]
    labels = [k for k, g in df.groups.mapping.items() for _ in g]
    res = [get_glycanova(df[[df.columns[0]] + cols], groups = labels, motifs = True, posthoc = False, feature_set = ['exhaustive', 'known'], random_state = s)[0].set_index('Glycan')['Redistribution p-val'] for s in (0, 1)]
    assert res[0].notna().any() and res[0].equals(res[1].loc[res[0].index])
    adjusted = get_glycanova(df[[df.columns[0]] + cols], groups = labels, motifs = True, posthoc = False, feature_set = ['exhaustive', 'known'], covariates = pd.Series(rng.normal(size = len(cols)), index = cols))[0]
    assert adjusted['Redistribution p-val'].notna().any()


def test_motif_frame_and_min_change():
    from glycowork.motif.analysis import preprocess_data
    df = glycomics_data_loader.human_ovarian_O_PMC4468167
    g1, g2 = list(df.group1), list(df.group2)
    tf, org = preprocess_data(df, group1 = g1, group2 = g2, motifs = True, feature_set = ['exhaustive', 'known'])[:2]
    # the reference counts a motif at 1 / sqrt(1 + its relatives), then moves a tenth of the way to the median: its weighted mean is -1/9 of the new median
    dag, ok = org.attrs['motif_dag'], ~tf.index.isin(org.attrs['absent'].index if 'absent' in org.attrs else [])
    w = np.array([1 / np.sqrt(1 + dag.in_degree(m) + dag.out_degree(m)) for m in tf.index]) * ok
    assert np.allclose(w @ tf.to_numpy() / w.sum(), -np.median(tf.to_numpy()[ok], axis = 0) / 9)
    # with 6 or more per group a motif is tested against a change of min_change, which only raises p-values; under 6 per group, and on glycans, nothing changes
    held, plain = [get_differential_expression(df, group1 = g1, group2 = g2, motifs = True, feature_set = ['exhaustive', 'known'], min_change = m).set_index('Glycan')['p-val'] for m in (0.03, 0)]
    assert len(g1) >= 6 and len(g2) >= 6 and (held >= plain - 1e-12).all() and (held > plain).any()
    small = [get_differential_expression(df, group1 = g1[:5], group2 = g2[:5], motifs = True, feature_set = ['exhaustive', 'known'], min_change = m)['p-val'].to_numpy() for m in (0.03, 0)]
    assert np.allclose(small[0], small[1], equal_nan = True)
    df = glycomics_data_loader.human_prostate_O_PMC8010466
    cols = [c for g in df.groups.mapping.values() for c in g]
    lab = [k for k, g in df.groups.mapping.items() for _ in g]
    held, plain = [get_glycanova(df[[df.columns[0]] + cols], groups = lab, motifs = True, posthoc = False, feature_set = ['exhaustive', 'known'], min_change = m)[0].set_index('Glycan')['p-val'] for m in (0.03, 0)]
    assert (held >= plain - 1e-12).all() and (held > plain).any()


def test_power_defaults():
    from scipy.stats import ttest_ind, ttest_rel
    from glycowork.glycan_data.stats import moderated_variance, _ttest_pvalue
    # homogeneous variances take the largest prior allowed, one eighth of the data's degrees of freedom, and the prior still borrows from the neighbors
    assert moderated_variance(np.full(30, 1.0), df_resid = 8.0)[1][0] == 9.0
    spread = np.array([0.5, 2.0, 0.5, 2.0])
    assert moderated_variance(spread, df_resid = 8.0, neighbors = [[1], [0], [3], [2]])[0][0] > 0.5
    # a variance without any spread (a glycosite's reference glycoform) is moderated but leaves the prior, globally and among neighbors, to the others
    s2 = np.random.default_rng(0).chisquare(5, 200) / 5
    base, flat = moderated_variance(s2, df_resid = 5.0), moderated_variance(np.r_[s2, np.zeros(20)], df_resid = 5.0)
    assert np.allclose(flat[0][:200], base[0]) and np.allclose(flat[1], base[1][0]) and (flat[0][200:] > 0).all()
    assert np.allclose(moderated_variance(np.r_[spread, 0.0], df_resid = 8.0, neighbors = [[1, 4], [0], [3], [2], [0]])[0][:4], moderated_variance(spread, df_resid = 8.0, neighbors = [[1], [0], [3], [2]])[0])
    # a residual carries the scale uncertainty, and without it stays scipy's
    x, y = np.array([1.0, 1.4, 0.8, 1.2]), np.array([1.9, 2.3, 2.0, 2.2])
    assert np.isclose(_ttest_pvalue(x, y), ttest_ind(x, y, equal_var = False)[1]) and np.isclose(_ttest_pvalue(x, y, paired = True), ttest_rel(x, y)[1])
    assert _ttest_pvalue(x, y, scale_var = 0.05) > _ttest_pvalue(x, y) and _ttest_pvalue(x, y, paired = True, scale_var = 0.05) > _ttest_pvalue(x, y, paired = True)
    # fewer than two values leave no variance, and a NaN leaves no ranks
    from glycowork.glycan_data.stats import _average_ranks
    assert np.isnan(_ttest_pvalue(x[:1], y)) and np.isnan(_ttest_pvalue(np.ones((2, 1)), np.ones((2, 3)))).all()
    assert np.isnan(_average_ranks(np.array([1.0, np.nan, 2.0]))).all()
    # an N-glycan table above 50 glycans is ALR for its glycans and CLR for its motifs
    df = glycomics_data_loader.human_serum_bacteremia_N_PMID33535571
    g1, g2 = df.groups.mapping['EC'], df.groups.mapping['SA']
    assert preprocess_data(df[[df.columns[0]] + list(g1) + list(g2)], group1 = list(g1), group2 = list(g2), motifs = True)[1].attrs['transform'] == 'CLR'
    assert preprocess_data(df[[df.columns[0]] + list(g1) + list(g2)], group1 = list(g1), group2 = list(g2))[1].attrs['transform'] == 'ALR'


def test_alr_reference_is_stable_between_groups():
    # A feature whose two group variances are equal but whose level differs between the groups used to be the ALR reference, and its shift moved
    # every other feature's log2FC; the reference now has to keep a stable log-ratio over all samples
    rng = np.random.default_rng(1)
    X = 2 ** rng.normal(4, 0.3, (30, 6))
    X[0] = 2 ** (6 + np.array([0.05, -0.05, 0, 0.85, 0.75, 0.8]))
    df = pd.DataFrame(X, columns = [f's{k}' for k in range(6)])
    df.insert(0, 'glycan', [f'Hex{k + 1}HexNAc2' for k in range(30)])
    g1, g2 = ['s0', 's1', 's2'], ['s3', 's4', 's5']
    scores, _, variances = get_procrustes_scores(df, g1, g2, random_state = 0)
    assert np.argmax(scores) != 0 and variances[0] > np.median(variances)
    res = get_differential_expression(df, group1 = g1, group2 = g2, transform = 'ALR', random_state = 0).set_index('Glycan')
    assert not res.drop('Hex1HexNAc2', errors = 'ignore')['significant'].any()
    # paired: the mean square of the paired differences
    _, _, paired_var = get_procrustes_scores(df, g1, g2, paired = True, random_state = 0)
    assert paired_var[0] > 0.45 and np.argmax(get_procrustes_scores(df, g1, g2, paired = True, random_state = 0)[0]) != 0


def test_formula_contrasts():
    # A formula of the samples' metadata runs every comparison through one linear model: the calls by groups are its translations, so each equals its formula
    rng = np.random.default_rng(11)
    glycans_m = ['Gal(b1-3)GalNAc', 'Neu5Ac(a2-3)Gal(b1-3)GalNAc', 'Gal(b1-3)[Neu5Ac(a2-6)]GalNAc', 'Neu5Ac(a2-3)Gal(b1-3)[Neu5Ac(a2-6)]GalNAc', 'GlcNAc(b1-6)[Gal(b1-3)]GalNAc',
                 'Gal(b1-4)GlcNAc(b1-6)[Gal(b1-3)]GalNAc', 'Fuc(a1-2)Gal(b1-3)GalNAc', 'GlcNAc(b1-3)GalNAc', 'Gal(b1-4)GlcNAc(b1-3)GalNAc', 'Neu5Ac(a2-6)GalNAc']
    samples_m = [f's{i}' for i in range(24)]
    X = 2 ** rng.normal(3, 0.5, (len(glycans_m), 24))
    X[1, 6:12] *= 3
    X[3, 18:] *= 4
    df_m = pd.DataFrame(X, columns = samples_m)
    df_m.insert(0, 'glycan', glycans_m)
    meta = pd.DataFrame({'genotype': pd.Categorical(np.repeat(['WT', 'KO'], 12), categories = ['WT', 'KO']), 'treatment': np.tile(np.repeat(['ctrl', 'drug'], 6), 2),
                         'age': rng.normal(50, 10, 24), 'subject': [f'p{i % 6 + 6 * (i // 12)}' for i in range(24)]}, index = samples_m)
    wt, ko = samples_m[:12], samples_m[12:]
    cmp = lambda a, b, cols: all(np.allclose(a.set_index('Glycan').loc[b['Glycan'], c].to_numpy(dtype = float), b.set_index('Glycan')[c].to_numpy(dtype = float), rtol = 1e-9, atol = 1e-12, equal_nan = True) for c in cols)
    cols = ['Log2FC', 'p-val', 'corr p-val', 'Effect size', 'Equivalence p-val', 'corr Levene p-val', 'Redistribution p-val', 'Residual p-val', 'Share shift']
    old = get_differential_expression(df_m, group1 = wt, group2 = ko, motifs = True, random_state = 0)
    new = get_differential_expression(df_m, formula = '~ genotype', metadata = meta, motifs = True, random_state = 0)
    assert cmp(old, new, cols) and new.attrs['test'] == 'moderated t-test of genotype: KO vs WT'
    assert cmp(new, get_differential_expression(df_m, formula = '~ genotype', contrast = ('genotype', 'KO', 'WT'), metadata = meta, motifs = True, random_state = 0), cols)
    cov = meta['age']
    assert cmp(get_differential_expression(df_m, group1 = wt, group2 = ko, motifs = True, covariates = cov, random_state = 0),
               get_differential_expression(df_m, formula = '~ genotype + age', metadata = meta, motifs = True, random_state = 0), cols)
    # paired samples are a random intercept per pair, with effect sizes and redistribution of the differences within pairs; the second pair of groups of an interaction its difference in differences
    paired_m = meta.iloc[:12].assign(subject = [f'p{i % 6}' for i in range(12)])
    sub = df_m.iloc[:, :13]
    pairs = get_differential_expression(sub, group1 = samples_m[:6], group2 = samples_m[6:12], paired = True, motifs = True, random_state = 0)
    assert cmp(pairs, get_differential_expression(sub, formula = '~ (1 | subject) + treatment', metadata = paired_m, motifs = True, random_state = 0), ['Log2FC', 'p-val', 'corr p-val', 'corr Levene p-val'])
    assert cmp(pairs, get_differential_expression(sub, formula = '~ subject + treatment', metadata = paired_m, motifs = True, random_state = 0), ['Log2FC', 'Effect size', 'corr Levene p-val', 'Redistribution p-val', 'Residual p-val', 'Share shift'])
    old = get_differential_expression(df_m, group1 = samples_m[:6], group2 = samples_m[12:18], interaction = (samples_m[6:12], samples_m[18:]), random_state = 0)
    new = get_differential_expression(df_m, formula = '~ genotype * treatment', contrast = 'genotype:treatment', metadata = meta.assign(genotype = meta['genotype'].astype(str).replace({'WT': 'a', 'KO': 'b'})), random_state = 0)
    assert cmp(old, new, cols[:5])
    expr = get_differential_expression(df_m, formula = '~ genotype * treatment', contrast = 'KO:drug - KO:ctrl - (WT:drug - WT:ctrl)', metadata = meta, random_state = 0)
    assert cmp(new, expr, ['Log2FC', 'p-val'])
    # a comparison of two of three groups pools the variance of all three, as R's lm does, and reads its estimate off the cell means
    meta3 = meta.assign(line = np.repeat(['A', 'B', 'C'], 8))
    three = get_differential_expression(df_m, formula = '~ line', contrast = ('line', 'C', 'A'), metadata = meta3, random_state = 0, moderate_variance = False).set_index('Glycan')
    alone = get_differential_expression(df_m, group1 = samples_m[:8], group2 = samples_m[16:], random_state = 0).set_index('Glycan')
    assert three.attrs['test'] == 't-test of line: C vs A' and three['p-val'].between(0, 1).all() and not np.allclose(three['p-val'], alone.loc[three.index, 'p-val'])
    an_old, ph_old = get_glycanova(df_m, groups = list(meta3['line']), motifs = True, random_state = 0)
    an_new, ph_new = get_glycanova(df_m, formula = '~ line', metadata = meta3, motifs = True, random_state = 0)
    assert cmp(an_old, an_new, ['F statistic', 'p-val', 'Effect size', 'Redistribution p-val', 'Residual p-val', 'Share shift']) and an_new.attrs['test'] == 'moderated F test of line'
    assert all(np.allclose(ph_old[k][['meandiff', 'p-adj']], ph_new[k][['meandiff', 'p-adj']]) for k in ph_old)
    an_old, ph_old = get_glycanova(df_m, groups = list(meta['genotype'].astype(str)), interaction = list(meta['treatment']), random_state = 0)
    an_new, ph_new = get_glycanova(df_m, formula = '~ genotype * treatment', test = 'genotype:treatment', metadata = meta.assign(genotype = meta['genotype'].astype(str)), random_state = 0)
    assert cmp(an_old, an_new, ['F statistic', 'p-val', 'Effect size']) and ph_new.keys() == ph_old.keys()
    # the default term passes over a factor that pairs samples; a numeric term gets its F test too; a covariate-adjusted ANOVA is the formula with the covariate
    rm = get_glycanova(df_m, formula = '~ subject + treatment', metadata = meta, random_state = 0)[0]
    assert rm.attrs['test'] == 'moderated F test of treatment' and rm.attrs['paired'] and rm['p-val'].between(0, 1).all()
    assert get_glycanova(df_m, formula = '~ genotype + age', test = 'age', metadata = meta, random_state = 0)[0]['p-val'].between(0, 1).all()
    assert cmp(get_glycanova(df_m, groups = list(meta3['line']), covariates = meta3['age'], random_state = 0)[0], get_glycanova(df_m, formula = '~ line + age', metadata = meta3, random_state = 0)[0], ['F statistic', 'p-val'])
    for kwargs, msg in ((dict(group1 = wt, group2 = ko), 'replaces group1'), (dict(sets = True), 'sets'), (dict(formula = '~ line', contrast = 'line'), 'degrees of freedom'), (dict(formula = '~ line'), 'Name the comparison')):
        with pytest.raises(ValueError, match = msg):
            get_differential_expression(df_m, metadata = meta3, **({'formula': '~ genotype'} | kwargs))
    # a contrast of slopes is the F test of the same term, and a level name may hold any symbol
    slopes = get_differential_expression(df_m, formula = '~ genotype * age', contrast = 'genotype:age', metadata = meta, motifs = True, random_state = 0)
    assert cmp(slopes, get_glycanova(df_m, formula = '~ genotype * age', test = 'genotype:age', metadata = meta, motifs = True, random_state = 0)[0], ['p-val']) and slopes['corr Levene p-val'].between(0, 1).all() and (slopes['Equivalence p-val'] == 1).all()
    odd = meta.assign(genotype = meta['genotype'].cat.rename_categories({'WT': '', 'KO': 'KO [a]-`b`'}))
    assert cmp(new := get_differential_expression(df_m, formula = '~ genotype', metadata = meta, random_state = 0), get_differential_expression(df_m, formula = '~ genotype', metadata = odd, random_state = 0), cols[:6])
    assert cmp(new, get_differential_expression(df_m, formula = '~ genotype', contrast = ('genotype', 'KO [a]-`b`', ''), metadata = odd, random_state = 0), cols[:6])
    with pytest.raises(ValueError, match = 'needs metadata'):
        get_differential_expression(df_m, formula = '~ genotype')
    with pytest.raises(ValueError, match = 'replaces groups'):
        get_glycanova(df_m, formula = '~ line', metadata = meta3, groups = list(meta3['line']))


def test_get_glycanova():
    # Create test data with THREE groups
    df = pd.DataFrame({
        'glycan': ['Gal(b1-4)GlcNAc', 'Man(a1-6)Man', 'Fuc(a1-2)Gal', 'Neu5Ac(a2-6)Gal'],
        'sample1': [100, 200, 150, 300],
        'sample2': [150, 250, 120, 280],  # Group 1
        'sample3': [120, 220, 140, 290],
        'sample4': [180, 280, 200, 350],
        'sample5': [200, 300, 180, 330],  # Group 2
        'sample6': [190, 290, 190, 340],
        'sample7': [220, 310, 210, 360],
        'sample8': [240, 330, 230, 380],  # Group 3
        'sample9': [230, 320, 220, 370]
    })
    # Three groups with three samples each
    groups = [1, 1, 1, 2, 2, 2, 3, 3, 3]
    # Any label names a group: symbols, an empty string, and numbers of mixed types give the results of plain labels
    plain, posthoc = get_glycanova(df, groups = groups, random_state = 0)
    for labels in ([['', 'KO [a]', 'KO `b`: c'][g - 1] for g in groups], [1, 1.0, 1, 2, 2, 2.0, 3, 3, 3]):
        res, ph = get_glycanova(df, groups = labels, random_state = 0)
        assert np.allclose(res['p-val'], plain['p-val']) and ph.keys() == posthoc.keys() and all(np.allclose(ph[k]['p-adj'], posthoc[k]['p-adj']) for k in ph)
    with pytest.raises(ValueError, match = 'more than once in the comparison'):
        get_glycanova(df.set_axis(['glycan'] + ['a', 'b', 'c'] * 3, axis = 1), groups = groups, random_state = 0)
    # Groups are inferred from a GlycoDataFrame that carries contrasts, exactly as in get_differential_expression
    gdf = GlycoDataFrame(df, contrasts = {f'sample{i}': f'g{(i - 1) // 3 + 1}' for i in range(1, 10)})
    assert 'Glycan' in get_glycanova(gdf, impute = False)[0].columns
    with pytest.raises(ValueError):
        get_glycanova(df, impute = False)
    for call in (lambda: get_glycanova(df, groups = groups + [3], impute = False), lambda: get_biodiversity(df, group1 = groups + [3]),
                 lambda: get_pca(df, groups = groups + [3])):  # a surplus label raised an IndexError or a seaborn length error
        with pytest.raises(ValueError, match = "10 group labels were given for 9 sample columns"):
            call()
    with warnings.catch_warnings():  # the pooled, moderated F handles a one-sample group; the Welch ANOVA it replaces was still computed and warned
        warnings.simplefilter('error', RuntimeWarning)
        assert get_glycanova('human_neutrophils_N_PMID37639587', groups = [1] * 4 + [2] * 4 + [3] * 4 + [4] * 3 + [5], random_state = 0)[0]['p-val'].between(0, 1).all()
    # Test basic functionality
    results, posthoc = get_glycanova(df, groups, impute = False)
    # Check results structure
    assert isinstance(results, pd.DataFrame)
    assert 'Glycan' in results.columns
    assert 'F statistic' in results.columns
    assert 'p-val' in results.columns
    assert 'corr p-val' in results.columns
    assert 'significant' in results.columns
    assert 'Effect size' in results.columns
    # Check posthoc results for all pairwise comparisons
    assert isinstance(posthoc, dict)
    if len(posthoc) > 0:  # If any significant differences found
        for _, result in posthoc.items():
            assert isinstance(result, pd.DataFrame)
            # Should have pairwise comparisons between groups
            assert len(result) == 3  # Number of pairwise comparisons for 3 groups = 3
    # Test with motifs enabled
    results_motifs, _ = get_glycanova(df, groups, motifs=True, impute=False)
    # grouped_BH corrects within families, of glycans and of the motif DAG, never below the raw p-value
    for motifs in (False, True):
        grouped = get_glycanova(df, groups = groups, motifs = motifs, impute = False, grouped_BH = True)[0]
        assert len(grouped) and (grouped['corr p-val'] >= grouped['p-val'] - 1e-12).all()
    assert isinstance(results_motifs, pd.DataFrame)
    assert len(results_motifs) > 0  # Should find some motifs
    # Test without posthoc
    results_no_posthoc, posthoc_empty = get_glycanova(df, groups, posthoc=False, impute=False)
    assert isinstance(results_no_posthoc, pd.DataFrame)
    assert posthoc_empty == {}  # Should be empty dict when posthoc=False
    clr_dict = {1: 2.0, 2: 1.0, 3: 1.5}
    results, posthoc = get_glycanova(df, groups, impute=False, custom_scale=clr_dict)
    # the studentized range matches scipy's adaptive integrals where they are accurate, and for two groups its exact form 2 * t.sf(q / sqrt(2), df) far below their 1e-11 floor
    from scipy.stats import studentized_range, t as t_dist
    q = np.array([0.0, 0.5, 2.0, 3.5, 5.0, 7.0])
    for k, dof in ((2, 3), (4, 12), (16, 60), (9, 2000)):
        assert np.allclose(_studentized_range_sf(q, k, dof), studentized_range.sf(q, k, dof), rtol = 0, atol = 1e-10)
    q = np.array([10.0, 30.0, 100.0, 1e4])
    for dof in (2, 7, 500):
        assert np.allclose(_studentized_range_sf(q, 2, dof), 2 * t_dist.sf(q / np.sqrt(2), dof), rtol = 1e-9, atol = 0)
    assert _studentized_range_sf(np.array([np.inf]), 3, 10)[0] == 0 and np.isnan(_studentized_range_sf(np.array([np.nan]), 3, 10)[0])
    assert _studentized_range_sf(np.linspace(0, 6, 200), 5, 20).shape == (200,)  # computed in chunks of 64
    # Covariates: the groups are tested by ANCOVA, so a glycan shifted by a covariate in two samples per group shows its group effect (p 0.36 bundled)
    rng = np.random.default_rng(1)
    glycans_c, samples_c = [f'Hex{i + 3}HexNAc{2 + i % 3}' for i in range(30)], [f's{i}' for i in range(24)]
    non = np.isin(np.arange(24), [0, 1, 8, 9, 16, 17])
    X = 2 ** (rng.normal(4, 0.4, (30, 1)) + rng.normal(0, 0.4, (30, 24)))
    X[:5, non] /= 16
    X[0, 16:] *= 2
    df_c = pd.DataFrame(X, columns = samples_c)
    df_c.insert(0, 'glycan', glycans_c)
    labels = [1] * 8 + [2] * 8 + [3] * 8
    plain = get_glycanova(df_c, groups = labels, impute = False, random_state = 0)[0].set_index('Glycan')
    adjusted, posthoc_c = get_glycanova(df_c, groups = labels, impute = False, random_state = 0, covariates = pd.Series(np.where(non, 'non', 'sec'), index = samples_c))
    adjusted = adjusted.set_index('Glycan')
    assert plain.loc[glycans_c[0], 'p-val'] > 0.05 and adjusted.loc[glycans_c[0], 'p-val'] < 1e-5 and list(posthoc_c) == adjusted.index[adjusted['significant']].tolist()
    # Motifs: the residual parts by ANCOVA and the redistribution by PERMANOVA on balances with their covariate part removed; a covariate that adds no column changes nothing
    skin = glycomics_data_loader.human_skin_O_PMC5871710_BCC
    samples_s = skin.columns[1:].tolist()
    labels_s = [1 + i % 3 for i in range(len(samples_s))]
    plain = get_glycanova(skin, groups = labels_s, motifs = True, random_state = 0)[0].set_index('Glycan')
    const = get_glycanova(skin, groups = labels_s, motifs = True, random_state = 0, covariates = pd.Series('x', index = samples_s))[0].set_index('Glycan')
    assert np.allclose(const.loc[plain.index, ['p-val', 'Redistribution p-val']], plain[['p-val', 'Redistribution p-val']], equal_nan = True)
    cov_s = pd.DataFrame({'status': rng.choice(['a', 'b'], len(samples_s)), 'age': rng.normal(50, 10, len(samples_s))}, index = samples_s)
    adjusted = get_glycanova(skin, groups = labels_s, motifs = True, random_state = 0, covariates = cov_s)[0]
    decomposed = adjusted['Residual p-val'].notna()
    assert decomposed.any() and adjusted.loc[decomposed, ['Residual p-val', 'Redistribution p-val']].stack().between(0, 1).all()
    # Interaction: the F of the additive model of groups and factor against one mean per cell, which for two groups and two levels is the square of the DE interaction t;
    # the post-hoc tests are the differences in differences of every two groups at every two levels
    from scipy.special import fdtrc
    rng = np.random.default_rng(5)
    glycans_i, samples_i = [f'Hex{i + 3}HexNAc{2 + i % 3}' for i in range(20)], [f's{i}' for i in range(24)]
    X_i = 2 ** rng.normal(4, 0.5, (20, 24))
    X_i[0, [14, 17, 20, 23]] *= 4
    df_i = pd.DataFrame(X_i, columns = samples_i)
    df_i.insert(0, 'glycan', glycans_i)
    a3, b3, kw = [0, 1, 2] * 8, [0] * 12 + [1] * 12, dict(impute = False, moderate_variance = False, gamma = 0)
    res, posthoc_i = get_glycanova(df_i, groups = a3, interaction = b3, **kw)
    res = res.set_index('Glycan')
    clr = preprocess_data(df_i, group1 = [f'{a}{b}' for a, b in zip(a3, b3)], group2 = [], experiment = 'anova', impute = False, gamma = 0)[0]
    D_add, D_full = np.column_stack([np.array(a3)[:, None] == np.arange(3), b3]).astype(float), ((np.array(a3) * 2 + np.array(b3))[:, None] == np.arange(6)).astype(float)
    for g in glycans_i[:5]:
        ssr_add, ssr_full = [np.linalg.lstsq(D, clr.loc[g].to_numpy(), rcond = None)[1][0] for D in (D_add, D_full)]
        F = (ssr_add - ssr_full) / 2 / (ssr_full / 18)
        assert np.isclose(res.loc[g, 'F statistic'], F) and np.isclose(res.loc[g, 'p-val'], fdtrc(2, 18, F))
    assert res.loc[glycans_i[0], 'significant'] and list(posthoc_i) == res.index[res['significant']].tolist() and res.attrs['test'] == 'F test of the interaction'
    assert list(posthoc_i[glycans_i[0]].columns) == ['group1', 'group2', 'factor1', 'factor2', 'meandiff', 'p-adj', 'lower', 'upper', 'reject'] and len(posthoc_i[glycans_i[0]]) == 3
    a2 = [0] * 6 + [1] * 6 + [0] * 6 + [1] * 6
    two = get_glycanova(df_i, groups = a2, interaction = b3, posthoc = False, **kw)[0].set_index('Glycan')
    de = get_differential_expression(df_i, group1 = samples_i[:6], group2 = samples_i[6:12], interaction = (samples_i[12:18], samples_i[18:]), **kw).set_index('Glycan')
    assert np.allclose(two.loc[de.index, 'p-val'], de['p-val'])
    # a glycan lost in one of six cells: its contrasts come from the censored test of their four cells, Holm-adjusted and without intervals, and those with the empty cell are the calls
    lost = pd.DataFrame(2 ** rng.normal(4, 0.5, (20, 36)), columns = [f's{i}' for i in range(36)])
    lost.loc[1] *= 8
    lost.loc[1, [f's{i}' for i in range(30, 36)]] = 0
    lost.insert(0, 'glycan', glycans_i)
    res, posthoc_i = get_glycanova(lost, groups = np.tile(np.repeat([0, 1, 2], 6), 2).tolist(), interaction = [0] * 18 + [1] * 18)
    contrasts = posthoc_i[glycans_i[1]]
    assert res.set_index('Glycan').loc[glycans_i[1], 'significant'] and contrasts['reject'].tolist() == [False, True, True] and contrasts[['lower', 'upper']].isna().all(axis = None)
    # Motifs: for two groups and two levels the marginal, residual, and redistribution tests are those of the DE interaction
    patients = skin.columns[1:].tolist()
    q_s, kw = [patients[:20:2], patients[1:20:2], patients[20::2], patients[21::2]], dict(motifs = True, moderate_variance = False, min_change = 0, gamma = 0, random_state = 0)
    res = get_glycanova(skin, groups = [0, 1] * 20, interaction = [0] * 20 + [1] * 20, **kw)[0].set_index('Glycan')
    de = get_differential_expression(skin, group1 = q_s[0], group2 = q_s[1], interaction = (q_s[2], q_s[3]), paired = False, **kw).set_index('Glycan')
    tests = ['p-val', 'Residual p-val', 'Redistribution p-val']
    assert de[tests].notna().any().all() and np.allclose(res.loc[de.index, tests], de[tests], equal_nan = True) and np.allclose(res.loc[de.index, 'Share shift'], de['Share shift'].abs(), equal_nan = True)
    for bad, msg in (([0] * 24, 'two or more factor levels'), ([0 if a == 2 else b for a, b in zip(a3, b3)], 'none for'), (b3[:-1], 'interaction')):
        with pytest.raises(ValueError, match = msg):
            get_glycanova(df_i, groups = a3, interaction = bad, impute = False)
    # a glycan lost at 24 days under butyrate alone, in three samples, is held to the detection test of 3 of 3 against 0 of 3 within that time point (p = 0.1), however large its censored F
    bu = glycomics_data_loader.human_colorectal_butyrate_O_PMID36669592
    labs = [c.rsplit('_', 1)[0] for c in bu.columns[1:]]
    res_bu = get_glycanova(bu, groups = [lab.replace('_bu', '') for lab in labs], interaction = ['bu' if lab.endswith('_bu') else 'ctrl' for lab in labs])[0].set_index('Glycan')
    assert np.isclose(res_bu.loc['Fuc(a1-2)Gal(b1-4)GlcNAc(b1-6)[Fuc(a1-2)Gal(b1-3)]GalNAc', 'p-val'], 0.1) and res_bu.loc['Fuc(a1-2)Gal(b1-4)GlcNAc(b1-6)[Fuc(a1-2)Gal(b1-3)]GalNAc', 'F statistic'] > 100
    # a covariate that the few samples measuring every part of a parent cannot tell from the groups leaves that redistribution untested, as in get_differential_expression, instead of failing the call
    crc = glycomics_data_loader.human_colorectal_O_PMC9254241
    res_crc = get_glycanova(crc, groups = list(crc.groups), motifs = True, covariates = pd.Series(np.random.default_rng(0).normal(size = len(crc.columns) - 1), index = crc.columns[1:]))[0]
    assert not res_crc.empty


def test_select_grouping():
    # Create test data
    cohort_a = pd.DataFrame({
        'sample1': [10, 20],
        'sample2': [15, 25]
    })
    cohort_b = pd.DataFrame({
        'sample3': [12, 22],
        'sample4': [18, 28]
    })
    glycans = ['Gal(b1-4)GlcNAc', 'Man(a1-6)Man']
    p_values = [0.04, 0.02]
    # Test without grouped BH
    glycan_groups, pval_groups = select_grouping(cohort_b, cohort_a, glycans, p_values, grouped_BH=False)
    assert len(glycan_groups) == 1
    assert "group1" in glycan_groups
    assert len(glycan_groups["group1"]) == len(glycans)
    # Test with grouped BH
    glycan_groups, pval_groups = select_grouping(cohort_b, cohort_a, glycans, p_values, grouped_BH=True)
    assert isinstance(glycan_groups, dict)
    assert isinstance(pval_groups, dict)
    # a grouping that leaves a glycan alone (one sialylated, one not) is no grouping, so all glycans stay one family
    sia_glycans = ['Neu5Ac(a2-3)Gal(b1-4)GlcNAc', 'Man(a1-6)Man']
    assert select_grouping(cohort_b, cohort_a, sia_glycans, p_values, grouped_BH = True) == ({'group1': sia_glycans}, {'group1': p_values})
    n_glycans = ['Man(a1-3)[Man(a1-6)]Man(b1-4)GlcNAc(b1-4)GlcNAc', 'Man(a1-2)Man(a1-3)[Man(a1-6)]Man(b1-4)GlcNAc(b1-4)GlcNAc',
                 'GlcNAc(b1-2)Man(a1-3)[GlcNAc(b1-2)Man(a1-6)]Man(b1-4)GlcNAc(b1-4)GlcNAc', 'Gal(b1-4)GlcNAc(b1-2)Man(a1-3)[GlcNAc(b1-2)Man(a1-6)]Man(b1-4)GlcNAc(b1-4)GlcNAc']
    glycan_groups, pval_groups = select_grouping(pd.DataFrame({'a': [1, 2, 3, 4]}), pd.DataFrame({'b': [2, 3, 4, 5]}), n_glycans, [0.01, 0.02, 0.03, 0.04], grouped_BH = True)
    assert sorted(unwrap(glycan_groups.values())) == sorted(n_glycans) and sorted(unwrap(pval_groups.values())) == [0.01, 0.02, 0.03, 0.04]


def test_get_biodiversity(sample_jtk_df):
    # Create more realistic glycan compositions based on biological patterns
    np.random.seed(42)  # For reproducibility
    # Helper function to generate realistic glycan proportions
    def generate_group_data(base_proportions, n_samples=3, noise_scale=0.15):
        samples = []
        for _ in range(n_samples):
            # Add multiplicative noise to preserve positivity
            noise = np.random.normal(1, noise_scale, len(base_proportions))
            noisy = base_proportions * noise
            # Normalize to sum to 100
            normalized = 100 * noisy / noisy.sum()
            samples.append(normalized)
        return np.array(samples)
    # Define realistic base proportions for two distinct glycan profiles
    # Based on patterns seen in real data where some glycans are dominant
    group1_base = np.array([35, 25, 15, 10, 8, 7])  # More even distribution
    group2_base = np.array([45, 30, 10, 8, 4, 3])   # More dominated by top glycans
    # Generate sample data
    group1_data = generate_group_data(group1_base, n_samples=3)
    group2_data = generate_group_data(group2_base, n_samples=3)
    # Create DataFrame with realistic glycan names
    df = pd.DataFrame({
        'glycan': [
            'Neu5Ac(a2-3)Gal(b1-3)GalNAc',
            'Neu5Ac(a2-3)Gal(b1-3)[Neu5Ac(a2-6)]GalNAc',
            'Gal(b1-4)GlcNAc(b1-6)[Gal(b1-3)]GalNAc',
            'Neu5Ac(a2-3)Gal(b1-3)[Gal(b1-4)GlcNAc(b1-6)]GalNAc',
            'Neu5Ac(a2-3)Gal(b1-4)GlcNAc(b1-6)[Gal(b1-3)]GalNAc',
            'Neu5Ac(a2-3)Gal(b1-4)GlcNAc(b1-6)[Neu5Ac(a2-3)Gal(b1-3)]GalNAc'
        ]
    })
    # Add sample columns
    for i in range(3):
        df[f'sample1_{i+1}'] = group1_data[i]
        df[f'sample2_{i+1}'] = group2_data[i]
    # Define groups for testing
    group1 = [f'sample1_{i+1}' for i in range(3)]
    group2 = [f'sample2_{i+1}' for i in range(3)]
    # Run biodiversity analysis
    results = get_biodiversity(df, group1, group2, metrics=['alpha', 'beta'])
    # Basic assertions
    assert isinstance(results, tuple), "Results should be a tuple"
    assert len(results) == 2, "Results should be consist of two DataFrames"
    stats, dist_matrix = results
    assert isinstance(stats, pd.DataFrame)
    assert isinstance(dist_matrix, pd.DataFrame) and list(dist_matrix.columns) == group1 + group2
    _, dist_matrix_bc = get_biodiversity(df, group1 = group1, group2 = group2, metrics = ['beta'], dist_func = 'braycurtis')
    assert not np.allclose(dist_matrix_bc.values, dist_matrix.values)
    assert 'Metric' in stats.columns, "Stats results should have a Metric column"
    assert 'p-val' in stats.columns, "Results should have a p-val column"
    # Additional assertions to verify realistic results
    assert len(stats) >= 2, "Should have at least alpha and beta diversity results"
    assert all(0 <= p <= 1 for p in stats['p-val']), "p-values should be between 0 and 1"
    # Optional: Check if the differences are detectable
    # The groups are designed to be different, so p-values should be < 0.05
    assert any(p < 0.05 for p in stats['p-val']), "Should detect differences between groups"
    results = get_biodiversity(df, group1, group2, metrics=['alpha', 'beta'], paired=True)
    df3 = df[['glycan'] + group1 + group2].copy()
    for i in range(3):
        df3[f'sample3_{i + 1}'] = group2_data[i] * 1.2
    results = get_biodiversity(df3, [1, 1, 1, 2, 2, 2, 3, 3, 3], [], metrics = ['alpha'])
    assert isinstance(results, tuple)
    results = get_biodiversity(df, group1, group2, metrics = ['beta'], motifs = True)
    assert isinstance(results, tuple)
    cgroups = [t for t in range(1, 9) for _ in range(3)]
    cstats, cdist = get_biodiversity(sample_jtk_df, cgroups, [], metrics = ['alpha'], circadian = True, timepoints = 8,
                                     interval = 3, periods = [12, 24])
    assert any('JTK' in m for m in cstats['Metric']), "Circadian mode should produce JTK rows"
    assert {'Period length', 'Lag phase', 'Amplitude'}.issubset(cstats.columns)
    assert isinstance(cdist, pd.DataFrame) and cdist.empty, "Beta diversity must be skipped under circadian"
    cstats_m, _ = get_biodiversity(sample_jtk_df, cgroups, [], metrics = ['alpha'], motifs = True, circadian = True,
                                   timepoints = 8, interval = 3, periods = [12, 24])
    assert any('JTK' in m for m in cstats_m['Metric'])
    cstats_b, cdist_b = get_biodiversity(sample_jtk_df, cgroups, [], metrics = ['beta'], circadian = True,
                                         timepoints = 8, interval = 3, periods = [12, 24])
    assert any('db-RDA' in m for m in cstats_b['Metric'])
    assert isinstance(cdist_b, pd.DataFrame) and not cdist_b.empty
    assert cstats.attrs['test'] == 'JTK_CYCLE per metric'
    one, listed = [get_biodiversity(sample_jtk_df, cgroups, [], circadian = True, timepoints = 8, interval = 3, periods = p, random_state = 0)[0] for p in (24, [24])]
    pd.testing.assert_frame_equal(one, listed)
    with pytest.raises(ValueError, match = 'no measured value'):
        get_biodiversity(df.assign(**{c: 0.0 for c in df.columns[1:]}), group1, group2)


@pytest.fixture
def sample_time_series_data():
    np.random.seed(42)
    glycans=['Gal(b1-4)GlcNAc','Man(a1-6)Man','Neu5Ac(a2-6)Gal','Fuc(a1-2)Gal',
             'GlcNAc(b1-4)GlcNAc','Neu5Ac(a2-3)Gal','Gal(b1-3)GalNAc']
    data={'glycan':glycans}
    timepoints=[0,4,8,12,24]
    replicates=3
    for t in timepoints:
        for r in range(1,replicates+1):
            col_name=f'T1_h{t}_r{r}'
            base_values=[]
            for i,glycan in enumerate(glycans):
                if i%3==0:
                    base=100+(t*10)
                elif i%3==1:
                    base=200-(t*5)
                else:
                    base=150+(t*np.sin(t/8))
                value=base+np.random.normal(0,base*0.05)
                base_values.append(max(0,value))
            data[col_name]=base_values
    return pd.DataFrame(data)


def test_get_biodiversity_paired_needs_equal_groups():
    df = pd.DataFrame({'glycan': ['Gal(b1-4)Glc', 'Man(a1-3)Man', 'Gal(b1-3)GalNAc'],
                       'a1': [1.0, 2.0, 3.0], 'a2': [1.5, 2.5, 3.5], 'a3': [1.2, 2.2, 3.2],
                       'b1': [2.0, 1.0, 4.0], 'b2': [2.5, 1.5, 4.5]})
    with pytest.raises(ValueError):
        get_biodiversity(df, group1 = ['a1', 'a2', 'a3'], group2 = ['b1', 'b2'], paired = True)
    with pytest.raises(ValueError, match = "No diversity test could be run"):
        get_biodiversity(df, group1 = ['a1', 'a2', 'a3'], group2 = ['b1', 'b2'], metrics = ['shannon'])
    with pytest.raises(ValueError, match = 'same size'):  # checked up front, so the glycoproteomics path raises it too instead of a numpy broadcast error
        get_biodiversity(glycoproteomics_data_loader.human_serum_igg_liverdisease_N_PMID36879659, paired = True)
    with pytest.raises(ValueError, match = 'needs timepoints'):
        get_biodiversity(df, group1 = ['a1', 'a2', 'a3', 'b1', 'b2'], group2 = [], circadian = True)


def test_get_biodiversity_richness_ignores_floors():
    # impute = False floors a glycan that is zero in a whole group; richness must not count it as present
    df = pd.DataFrame({'glycan': ['Gal(b1-4)Glc', 'Man(a1-3)Man', 'Gal(b1-3)GalNAc', 'Fuc(a1-2)Gal', 'GlcNAc(b1-4)GlcNAc'],
                       'a1': [1.0, 2.0, 3.0, 4.0, 0.0], 'a2': [1.5, 2.5, 3.5, 4.0, 0.0], 'a3': [1.2, 2.2, 3.2, 4.0, 0.0],
                       'b1': [2.0, 1.0, 4.0, 1.0, 1.0], 'b2': [2.5, 1.5, 4.5, 1.0, 1.0], 'b3': [2.0, 1.0, 4.0, 1.0, 1.0]})
    res = get_biodiversity(df, group1 = ['a1', 'a2', 'a3'], group2 = ['b1', 'b2', 'b3'], metrics = ['alpha'])[0].set_index('Metric')
    assert res.loc['species_richness', ['Group1 mean', 'Group2 mean']].tolist() == [4.0, 5.0]
    # richness constant within each group has zero variance, so the t statistic is infinite; complete separation gets the exact rank-test p-value instead of ~1e-323
    assert res.loc['species_richness', 'p-val'] == 2 / 20 and res.loc['species_richness', 'Effect size'] == np.inf
    res = \
    get_biodiversity(df, group1 = ['a1', 'a2', 'a3'], group2 = ['b1', 'b2', 'b3'], metrics = ['alpha'], paired = True)[
        0].set_index('Metric')
    assert res.loc['species_richness', 'p-val'] == 2 / 8
    res = get_biodiversity(df, group1 = ['a1', 'a2', 'a3'], group2 = ['b1', 'b2', 'b3'], metrics = ['alpha'], motifs = True, feature_set = ['exhaustive'])[0].set_index('Metric')
    assert res.loc['species_richness', 'Group1 mean'] < res.loc['species_richness', 'Group2 mean']  # GlcNAc only occurs in group 2


def test_get_biodiversity_glycoproteomics():
    df = glycoproteomics_data_loader.human_serum_igg_liverdisease_N_PMID36879659
    out, dist = get_biodiversity(df, random_state = 42)
    # alpha diversity is each glycosite's microheterogeneity, not whole-sample diversity over glycopeptides
    alpha = out[~out['Metric'].str.startswith('Beta')]
    assert set(alpha['Metric']) == {f'{s}_{m}' for s in ('P01857_180', 'P01859_176', 'P01860_227', 'P01861_177') for m in ('species_richness', 'shannon_diversity', 'simpson_diversity')}
    assert alpha[['Group1 mean', 'Group2 mean', 'p-val', 'corr p-val']].notna().all().all()
    assert (alpha.loc[alpha['Metric'].str.endswith('shannon_diversity'), 'Group1 mean'] < np.log(
        45)).all()  # bounded by a site's glycoforms (at most 44 here), unlike the whole-sample index over all 162
    milk = get_biodiversity(glycoproteomics_data_loader.human_milk_N_PMID34087070, metrics = ['alpha'])[0].set_index(
        'Metric')
    assert milk.loc[
               'Q08431_238_species_richness', 'p-val'] == 2 / 10  # richness 2 in both measured colostrum samples, 3 in all mature ones; the t-test gave p = 5e-324
    assert dist.shape == (len(df.group1) + len(df.group2),) * 2 and np.isfinite(dist.to_numpy()).all()
    sites = ['P1_10_H5N4', 'P1_10_H5N4F1', 'P1_10_H4N4', 'P2_20_H3N4', 'P2_20_H5N2']
    gp = pd.DataFrame({'ID': sites, 'a1': [5.0, 3.0, 2.0, 1.0, 1.0], 'a2': [6.0, 2.0, 2.0, 1.0, 2.0], 'a3': [5.0, 3.0, 1.0, 2.0, 1.0],
                       'b1': [9.0, 0.5, 0.5, 1.0, 1.0], 'b2': [10.0, 0.4, 0.6, 2.0, 1.0], 'b3': [9.0, 0.6, 0.4, 1.0, 2.0]})
    res = get_biodiversity(gp, group1 = ['a1', 'a2', 'a3'], group2 = ['b1', 'b2', 'b3'], metrics = ['alpha'], glycoproteomics = True)[0].set_index('Metric')
    assert res.loc['P1_10_shannon_diversity', 'Group2 mean'] < res.loc['P1_10_shannon_diversity', 'Group1 mean']  # site P1_10 collapses onto one glycoform in group 2
    # a site missing in some sample leaves no glycoform for the beta distance; that raises instead of an all-zero matrix that PERMANOVA calls significant
    gp.loc[gp['ID'].str.startswith('P1_'), 'b1'] = 0.0
    gp.loc[gp['ID'].str.startswith('P2_'), 'a1'] = 0.0
    with pytest.raises(ValueError, match = r"metrics = \['alpha'\]"):
        get_biodiversity(gp, group1 = ['a1', 'a2', 'a3'], group2 = ['b1', 'b2', 'b3'], metrics = ['beta'])
    three = pd.DataFrame(np.random.default_rng(1).uniform(1, 10, (5, 9)), columns = [f'{g}{i}' for g in 'abc' for i in range(1, 4)])
    three.insert(0, 'ID', sites)
    metrics = get_biodiversity(three, group1 = [0, 0, 0, 1, 1, 1, 2, 2, 2], group2 = [], metrics = ['alpha'], glycoproteomics = True)[0]['Metric'].tolist()
    assert 'P1_10_shannon_diversity (ANOVA)' in metrics and not any('species_richness' in m for m in metrics)  # richness is constant per site here, so it gets no ANOVA
    # a site missing in a sample has no diversity there: JTK needs every timepoint replicate, and a group comparison two samples per group
    timed = pd.DataFrame(np.random.default_rng(0).uniform(1, 10, (5, 12)), columns = [f'T{t}_r{r}' for t in range(4) for r in range(3)])
    timed.insert(0, 'ID', sites)
    timed.loc[timed['ID'].str.startswith('P1_'), 'T0_r0'] = np.nan
    jtk = get_biodiversity(timed, group1 = [t for t in range(4) for _ in range(3)], group2 = [], metrics = ['alpha'], glycoproteomics = True, circadian = True, timepoints = 4, periods = [4], interval = 1)[0]
    assert sorted(jtk['Metric']) == [f'P2_20_{m} (JTK)' for m in ('shannon_diversity', 'simpson_diversity', 'species_richness')]
    gp = pd.DataFrame(np.random.default_rng(0).uniform(1, 10, (5, 6)), columns = ['a1', 'a2', 'a3', 'b1', 'b2', 'b3'])
    gp.insert(0, 'ID', sites)
    gp.loc[gp['ID'].str.startswith('P2_'), ['a1', 'a2']] = np.nan
    assert all(m.startswith('P1_10_') for m in get_biodiversity(gp, group1 = ['a1', 'a2', 'a3'], group2 = ['b1', 'b2', 'b3'], metrics = ['alpha'], glycoproteomics = True)[0]['Metric'])


def test_get_biodiversity_glycoproteomics_moderated():
    # the variance of each index is moderated over all glycosites
    rng, g1, g2 = np.random.default_rng(0), ['a1', 'a2', 'a3', 'a4'], ['b1', 'b2', 'b3', 'b4']
    table = pd.DataFrame(rng.lognormal(3, 0.3, (60, 8)), columns = g1 + g2, index = [f'P{i // 3}_10_{c}' for i, c in zip(range(60), ['H5N4', 'H5N4A1', 'H5N4A2'] * 20)])
    run = lambda table, **kwargs: get_biodiversity(table.rename_axis('ID').reset_index(), metrics = ['alpha'], glycoproteomics = True, **kwargs)[0]
    share = preprocess_data(table.rename_axis('ID').reset_index(), group1 = g1, group2 = g2, experiment = 'diff', glycoproteomics = True, impute = False, random_state = 0, motif_dag = False)[1].loc[table.index, g1 + g2].to_numpy().reshape(20, 3, 8)
    share = share / share.sum(axis = 1, keepdims = True)
    H, sites = -(share * np.log(share)).sum(axis = 1), [f'P{i}_10_shannon_diversity' for i in range(20)]
    d, res = H[:, 4:] - H[:, :4], run(table, group1 = g1, group2 = g2)
    assert np.allclose(res.set_index('Metric').loc[sites, 'p-val'], _moderated_test((H[:, :4].var(axis = 1, ddof = 1) + H[:, 4:].var(axis = 1, ddof = 1)) / 2, 6, est = d.mean(axis = 1), var = 0.5)[0]) and res.attrs['test'].startswith('moderated')
    # pairs have a random intercept each, and a site with two complete pairs keeps the samples measured without their partner
    holes, subjects = table.copy(), pd.DataFrame({'group': ['a'] * 4 + ['b'] * 4, 'subject': list('stuv') * 2}, index = g1 + g2)
    holes.loc[[i for i in table.index if i.startswith('P1_')], 'a1'], holes.loc[[i for i in table.index if i.startswith('P2_')], ['a1', 'a2', 'b3']] = np.nan, np.nan
    pairs, by_formula = [run(table, **k).set_index('Metric')['p-val'] for k in (dict(group1 = g1, group2 = g2, paired = True), dict(formula = '~ group + (1 | subject)', metadata = subjects))]
    assert np.allclose(pairs, by_formula.loc[pairs.index]) and (pairs.loc[sites] < 0.05).sum() <= 3
    pairs = run(holes, group1 = g1, group2 = g2, paired = True).set_index('Metric')['p-val']
    assert not pairs.index.str.startswith('P2_').any() and 'P1_10_shannon_diversity' in pairs.index and len(pairs) == 57
    several = run(table, group1 = [1, 1, 1, 2, 2, 2, 3, 3], group2 = []).set_index('Metric')
    groups = [H[:, :3], H[:, 3:6], H[:, 6:]]
    ssw = sum(((g - g.mean(axis = 1, keepdims = True)) ** 2).sum(axis = 1) for g in groups)
    ssb = sum(g.shape[1] * (g.mean(axis = 1) - H.mean(axis = 1)) ** 2 for g in groups)
    assert np.allclose(several.loc[[f'{s} (ANOVA)' for s in sites], 'p-val'], _moderated_test(ssw / 5, 5, ssh = ssb, q = 2)[0])
    meta = pd.DataFrame({'group': list('uuuuvvvv'), 'batch': list('klklklkl')}, index = g1 + g2)
    assert run(table, formula = '~ group + batch', metadata = meta).attrs['test'] == 'moderated linear model of group per metric'
    # a site with one glycoform in every sample of a group shows no variance there, so its p-value is no smaller than that of complete separation
    table.loc[['P0_10_H5N4A1', 'P0_10_H5N4A2'], g1] = 0.0
    assert run(table, group1 = g1, group2 = g2).set_index('Metric').filter(like = 'P0_10_', axis = 0)['p-val'].min() >= 2 / 70
    table.loc['P0_10_H5N4A1', g1] = [1e-4, 0.0, 2e-4, 0.0]  # nor does one with traces of a second glycoform
    assert run(table, group1 = g1, group2 = g2).set_index('Metric').loc[['P0_10_shannon_diversity', 'P0_10_simpson_diversity'], 'p-val'].min() >= 2 / 70


def test_permanova_design():
    from glycowork.glycan_data.stats import _linear_fit
    rng = np.random.default_rng(3)
    meta = pd.DataFrame({'g': list('aabbcc') * 4, 'b': list('xy') * 12, 's': [f's{i // 3}' for i in range(24)], 'age': rng.normal(size = 24)}, index = [f'c{i}' for i in range(24)])
    Y = rng.normal(size = (5, 24)) + (meta.g == 'a').to_numpy()
    dist = np.sqrt(((Y[:, :, None] - Y[:, None]) ** 2).sum(axis = 0))
    for formula, spec in (('~ g', 'g'), ('~ g + b', 'g'), ('~ g * b', 'g:b'), ('~ s + g', ('g', 'b', 'a')), ('~ age + g', 'age')):
        design = _design_matrix(meta, formula)
        hypothesis = _hypothesis(design, spec)
        fit = _linear_fit(Y, design, hypothesis)
        f, p = permanova_design(dist, design, hypothesis, permutations = 99, random_state = 0)
        assert np.isclose(f, (fit['ssh'].sum() / len(np.atleast_2d(hypothesis[1]))) / (fit['ssr'].sum() / fit['dfr'][0]))  # Euclidean distances split into the sums of squares of the features
        assert 0.01 <= p <= 1
    design = _design_matrix(meta, '~ g')
    f, p = permanova_design(dist, design, _hypothesis(design, 'g'), permutations = 1999, random_state = 0)
    old_f, old_p = permanova_with_permutation(pd.DataFrame(dist), meta.g.tolist(), permutations = 1999, random_state = 0)
    assert np.isclose(f, old_f) and abs(p - old_p) < 0.02
    design = _design_matrix(meta.iloc[:3].assign(z = [0.1, 0.5, 0.2]), '~ g + z')
    assert np.isnan(permanova_design(dist[:3, :3], design, _hypothesis(design, 'g'))).all()


def test_get_biodiversity_formula():
    df = glycomics_data_loader.human_skin_O_PMC5871710_BCC
    old = get_biodiversity(df, permutations = 99)[0]
    pd.testing.assert_frame_equal(get_biodiversity(df, formula = '~ subject + group', test = ('group', df.group2.name, df.group1.name), permutations = 99)[0], old)
    # ignoring the pairs, the differences between patients hide in the residuals of the PERMANOVA
    unpaired = get_biodiversity(df, group1 = list(df.group1), group2 = list(df.group2), paired = False, permutations = 99)[0].set_index('Metric')
    assert old.set_index('Metric').loc['Beta diversity (PERMANOVA)', 'Effect size'] > unpaired.loc['Beta diversity (PERMANOVA)', 'Effect size']
    df = glycomics_data_loader.human_colorectal_butyrate_O_PMID36669592
    res, dist = get_biodiversity(df, formula = '~ group + C(day)', permutations = 99)
    assert sorted(res['Metric']) == ['Beta diversity (PERMANOVA)', 'shannon_diversity', 'simpson_diversity', 'species_richness'] and dist.shape == (len(df.metadata),) * 2
    assert res.set_index('Metric')['Difference'].drop('Beta diversity (PERMANOVA)').notna().all() and res.attrs['test'] == 'linear model of group per metric'
    assert get_biodiversity(df, formula = '~ day + group', metrics = ['alpha'])[0].set_index('Metric').loc['species_richness', 'p-val'] < 0.01  # a trend over the days
    several = get_biodiversity(df, formula = '~ C(day) + group', permutations = 99)[0]
    assert {'shannon_diversity (ANOVA)', 'Beta diversity (PERMANOVA)'} <= set(several['Metric']) and 'Difference' not in several
    with pytest.raises(ValueError, match = 'replaces group1'):
        get_biodiversity(df, group1 = list(df.group1), group2 = list(df.group2), formula = '~ group')
    # a richness that follows the group exactly leaves no variance beside the batch, and gets the p-value of complete separation
    table = pd.DataFrame(np.random.default_rng(0).uniform(1, 2, (5, 8)), columns = list('abcdefgh'))
    table.iloc[4, :4] = 0
    table.insert(0, 'glycan', ['Gal(b1-4)Glc', 'Man(a1-3)Man', 'Gal(b1-3)GalNAc', 'Fuc(a1-2)Gal', 'GlcNAc(b1-4)GlcNAc'])
    meta = pd.DataFrame({'group': list('uuuuvvvv'), 'batch': list('klklklkl')}, index = list('abcdefgh'))
    row = get_biodiversity(table, formula = '~ group + batch', metadata = meta, metrics = ['alpha'])[0].set_index('Metric').loc['species_richness']
    assert np.isclose(row['Difference'], 1) and np.isclose(row['p-val'], 2 / 70) and row['Effect size'] == np.inf
    # each glycosite's microheterogeneity
    df = glycoproteomics_data_loader.human_serum_igg_liverdisease_N_PMID36879659
    meta = df.metadata.assign(batch = ['k', 'l'] * (len(df.metadata) // 2) + ['k'] * (len(df.metadata) % 2))
    assert len(get_biodiversity(df, formula = '~ group + batch', metadata = meta, metrics = ['alpha'])[0]) == 12


def test_get_time_series(sample_time_series_data):
    df = sample_time_series_data
    results = get_time_series(df, impute=False)
    assert isinstance(results, pd.DataFrame)
    assert 'Glycan' in results.columns
    assert 'p-val' in results.columns
    results = get_time_series(df, impute=False, degree=2)
    df2 = df.set_index('glycan').T
    results = get_time_series(df2, impute=False)
    results = get_time_series(df, impute=False, transform="ALR")
    results = get_time_series(df, impute=False, transform="Nothing")
    results = get_time_series(df, impute=False, motifs=True)
    # Zeros kept by impute = False are floored before the log-ratios, so every glycan still gets a trend
    df_zero = df.copy()
    df_zero.iloc[0, 1:4] = 0
    for transform in ['CLR', 'ALR']:
        assert get_time_series(df_zero, impute = False, transform = transform)['p-val'].notna().all()
    # Compositions carry no linkage dash, which used to flip them into the sample axis
    df_comp = df.assign(glycan = [f'Hex{k}HexNAc4' for k in range(3, 3 + len(df))])
    assert get_time_series(df_comp, impute = False, random_state = 0).equals(get_time_series(df_comp.set_index('glycan').T, impute = False, random_state = 0))
    try:
        results = get_time_series(df, impute = False, transform = "wrong")
        return False
    except:
        pass
    with pytest.raises(ValueError):  # sample columns have to carry their timepoint
        get_time_series(pd.DataFrame({'glycan': ['Gal(b1-4)Glc', 'Man(a1-3)Man'],
                                      'sampleA': [1.0, 2.0], 'sampleB': [2.0, 3.0]}), impute = False)
    # Units after the timepoint read as units before it
    base = get_time_series(df, impute = False).set_index('Glycan')
    late = df.rename(columns = lambda c: c if c == 'glycan' else f"{c.split('_')[0]}_{c.split('_')[1][1:]}h_{c.split('_')[2]}")
    assert np.allclose(get_time_series(late, impute = False).set_index('Glycan').loc[base.index, 'p-val'], base['p-val'])
    # A formula fits the same linear model: '~ time' (read from the sample names) is the call without one, and '~ time * group' tests whether trends differ between groups
    assert np.allclose(get_time_series(df, impute = False, formula = '~ time').set_index('Glycan').loc[base.index, 'p-val'], base['p-val'])
    samples = df.columns[1:]
    meta = pd.DataFrame({'time': [float(c.split('_')[1][1:]) for c in samples], 'group': pd.Categorical(['a', 'b', 'b'] * 5)}, index = samples)
    steep = df.copy()
    steep.loc[1, samples[::3]] *= 2 ** (meta['time'].to_numpy()[::3] / 6)
    res = get_time_series(steep, impute = False, metadata = meta, formula = '~ time * group')
    assert res.attrs['test'] == 'moderated test of time:group' and res.iloc[0]['Glycan'] == df['glycan'][1] and res.iloc[0]['Change'] < 0
    assert res.iloc[0]['corr p-val'] < 0.05
    with pytest.raises(ValueError, match = 'replaces covariates'):
        get_time_series(df, formula = '~ time', covariates = meta['group'])
    with pytest.raises(ValueError, match = 'no numeric variable'):
        get_time_series(df, metadata = meta, formula = '~ group')
    # Several sampleIDs: replicates of one sampleID and timepoint count as one sample, and each sampleID is compared with itself, as the formula over the same names says
    rng, names = np.random.default_rng(0), [f'Hex{h}HexNAc{n}' for h in range(3, 11) for n in range(2, 7)]
    cols, share, ignored = [f'T{s}_h{t}_r{r}' for s in range(3) for t in (0, 4, 8, 12, 24) for r in range(3)], [], []
    for _ in range(10):  # three technical replicates of each of 15 samples, without any trend
        y = np.repeat(rng.normal(0, 0.4, (40, 15)), 3, axis = 1) + np.repeat(rng.normal(0, 0.1, (40, 3)), 15, axis = 1) + rng.normal(0, 0.1, (40, 45))
        noise = pd.DataFrame(2.0 ** (6 + y), columns = cols)
        noise.insert(0, 'glycan', names)
        res = get_time_series(noise)
        share.append((res['p-val'] < 0.05).mean())
        ignored.append((get_time_series(noise, formula = '~ time')['p-val'] < 0.05).mean())
    assert np.mean(share) < 0.08 < 0.15 < np.mean(ignored) and res.attrs['alpha'] == pytest.approx(get_alphaN(15))
    same = get_time_series(noise, formula = '~ subject + time + (1 | sample)').set_index('Glycan')['p-val']
    assert np.allclose(res.set_index('Glycan')['p-val'], same[res['Glycan']])
    single = noise[['glycan'] + cols[::3]]  # one replicate each
    assert np.allclose(get_time_series(single).set_index('Glycan').loc[names, 'p-val'], get_time_series(single, formula = '~ time + (1 | subject)').set_index('Glycan').loc[names, 'p-val'])
    age = noise[['glycan'] + cols[:6]].set_axis(['glycan'] + [f'K{i}_{30 + 7 * i ** 2}_{r}' for i in range(3) for r in (1, 2)], axis = 1)  # one age per person
    assert get_time_series(age).attrs['alpha'] == pytest.approx(get_alphaN(3))
    by_sex = pd.Series([c[1] == '0' for c in cols], index = cols)  # a covariate that differs between the sampleIDs
    assert get_time_series(noise, covariates = by_sex)['p-val'].between(0, 1).all()


def test_get_SparCC():
    df1 = sample_comp_glycomics_data()
    df2 = sample_comp_glycomics_data_corr()

    for corr, pvals in [
        get_SparCC(df1, df2),
        get_SparCC(df1, df2, transform="ALR"),
        get_SparCC(df1, df2, transform="Nothing"),
        get_SparCC(df1, df2, motifs=True),
        get_SparCC(df1, df2, partial_correlations=True),
    ]:
        assert isinstance(corr, pd.DataFrame)
        assert isinstance(pvals, pd.DataFrame)
        assert ((pvals.values >= 0) & (pvals.values <= 1)).all()
        # Motif mode corrects each motif family on its own instead of treating the whole matrix as one, so the two disagree
    _, grouped = get_SparCC(df1, df2, motifs = True)
    _, flat = get_SparCC(df1, df2, motifs = False)
    assert grouped.shape != flat.shape or not np.allclose(grouped.values, flat.values)
    # six samples: exact Spearman p-values, so a perfect rank correlation is 2 of 720 orders, never the t approximation's p far below that
    corr6, pvals6 = get_SparCC(df1.iloc[:, :7], df2.iloc[:, :7], transform = "Nothing")
    assert (corr6.abs().values > 1 - 1e-9).any() and (pvals6.values >= 2 / 720 - 1e-12).all()
    # two tables that share nothing but the difference between two groups correlate through it, and no longer given the groups; what they share within the groups stays
    rng, group = np.random.default_rng(0), np.repeat(['a', 'b'], 12)
    shift, shared = np.outer(rng.normal(0, 2, 20), group == 'b'), rng.normal(0, 1, 24)
    tables = []
    for _ in range(2):
        y = shift + rng.normal(0, 0.3, (20, 24))
        y[0] = shared + rng.normal(0, 0.1, 24)
        tables.append(pd.DataFrame(2.0 ** (6 + y), columns = [f's{i}' for i in range(24)]))
        tables[-1].insert(0, 'glycan', [f'Hex{h}HexNAc{n}' for h in range(3, 8) for n in range(2, 6)])
    meta = pd.DataFrame({'group': group}, index = tables[0].columns[1:])
    plain, given = get_SparCC(*tables, transform = 'Nothing'), get_SparCC(*tables, transform = 'Nothing', metadata = meta, formula = '~ group')
    assert (plain[1] < 0.01).to_numpy().mean() > 0.3 and (given[1] < 0.01).to_numpy().sum() == 1 and given[1].iloc[0, 0] < 0.01 and given[0].attrs['test'] == "Spearman given '~ group'"
    first = get_SparCC(*tables, transform = 'Nothing', metadata = meta.iloc[:20], formula = '~ group')  # the samples metadata describes
    assert first[0].attrs['n'] == 20
    for bad, kw in [('needs metadata', {}), ('use one of them', {'metadata': meta, 'partial_correlations': True}), ('degrees of freedom', {'metadata': meta.assign(group = [f'g{i}' for i in range(24)])})]:
        with pytest.raises(ValueError, match = bad):
            get_SparCC(*tables, formula = '~ group', **kw)
    with pytest.raises(ValueError, match = "'~ subject'"):
        get_SparCC(*tables, metadata = meta.assign(subject = np.tile(np.arange(12), 2).astype(str)), formula = '~ group + (1 | subject)')


def test_get_SparCC_uncertain_topology():
    # Fractional motif annotations must survive into the correlation matrix; a zeroed-out motif row makes spearmanr return bare scalars instead of a matrix
    df1 = sample_comp_glycomics_data()
    df1.loc[len(df1)] = ["{Fuc(a1-3/6)}Gal(b1-4)GlcNAc(b1-2)Man(a1-3)[Man(a1-6)]Man(b1-4)GlcNAc(b1-4)GlcNAc"] + list(df1.iloc[0, 1:] * 1.3)
    corr, pvals = get_SparCC(df1, sample_comp_glycomics_data_corr(), motifs=True, transform="CLR")
    assert np.isfinite(corr.values).all()


def test_get_SparCC_ec_csv(tmp_path):
    df1 = sample_comp_glycomics_data()
    df2 = sample_comp_glycomics_data_corr()
    df1.to_csv(tmp_path / "df1.csv", index = False)
    df2.to_csv(tmp_path / "df2.csv", index = False)
    corr, pvals = get_SparCC(str(tmp_path / "df1.csv"), str(tmp_path / "df2.csv"))
    assert isinstance(corr, pd.DataFrame)
    assert isinstance(pvals, pd.DataFrame)


def test_get_SparCC_ec_xlsx(tmp_path):
    df1 = sample_comp_glycomics_data()
    df2 = sample_comp_glycomics_data_corr()
    df1.to_excel(tmp_path / "df1.xlsx", index = False)
    df2.to_excel(tmp_path / "df2.xlsx", index = False)
    corr, pvals = get_SparCC(str(tmp_path / "df1.xlsx"), str(tmp_path / "df2.xlsx"))
    assert isinstance(corr, pd.DataFrame)
    assert isinstance(pvals, pd.DataFrame)


def test_get_SparCC_ec_col_mismatch():
    df1 = sample_comp_glycomics_data()
    df2 = sample_comp_glycomics_data_corr()
    df2 = df2[df2.columns[::-1]]
    corr, pvals = get_SparCC(df1, df2)
    assert isinstance(corr, pd.DataFrame)
    assert isinstance(pvals, pd.DataFrame)


def test_get_SparCC_ec_inval_transform():
    df1 = sample_comp_glycomics_data()
    df2 = sample_comp_glycomics_data_corr()
    with pytest.raises(ValueError):
        get_SparCC(df1, df2, transform = "Invalid")
    with pytest.raises(ValueError, match = "samples but df2 has"):
        get_SparCC(df1.drop(columns = df1.columns[1]), df2)


def test_get_roc():
    df = pd.DataFrame({
        'glycan': ['Gal(b1-4)GlcNAc', 'Man(a1-6)Man', 'Neu5Ac(a2-6)Gal', 'Fuc(a1-3)GlcNAc'],
        'sample1': [100, 200, 150, 300],
        'sample2': [110, 220, 140, 280],
        'sample3': [120, 210, 160, 290],
        'sample4': [500, 600, 450, 700],
        'sample5': [480, 580, 470, 680],
        'sample6': [520, 620, 430, 720]
    })
    group1 = ['sample1', 'sample2', 'sample3']
    group2 = ['sample4', 'sample5', 'sample6']
    results = get_roc(df, group1, group2)
    assert isinstance(results, list)
    assert all(isinstance(x, tuple) for x in results)
    df = sample_comp_glycomics_data()
    group1 = [k for k in df.columns if 'control' in k]
    group2 = [k for k in df.columns if 'tumor' in k]
    results = get_roc(df, group1, group2)
    results = get_roc(df, group1, group2, multi_score = True)
    # In motif mode the containment DAG preprocess_data already built is used to collapse collinear parent/child pairs
    _, _, selected = get_roc(df, group1, group2, multi_score = True, motifs = True)
    assert not any(p in selected and c in selected for p, c in get_motif_dag(selected).edges())
    df['sample7'] = [1000, 200, 400, 300, 100]
    df['sample8'] = [1100, 250, 410, 380, 150]
    df['sample9'] = [1050, 180, 380, 290, 120]
    groups = [1, 2]*6 + [3]*3
    results = get_roc(df, groups, [])


def test_roc_and_pca_match_sklearn():
    from sklearn.decomposition import PCA
    from sklearn.metrics import roc_auc_score, roc_curve
    from glycowork.glycan_data.stats import _roc_auc, _roc_curve, _pca
    rng = np.random.default_rng(0)
    for _ in range(300):
        n = int(rng.integers(2, 40))
        y = np.r_[0, 1, rng.integers(0, 2, n)]
        s = rng.integers(0, 6, n + 2).astype(float) if rng.random() < 0.5 else rng.normal(size = n + 2)
        fpr, tpr = _roc_curve(y, s)
        ref = roc_curve(y, s)
        assert np.array_equal(fpr, ref[0]) and np.array_equal(tpr, ref[1])
        assert _roc_auc(y, s) == roc_auc_score(y, s)
    for shape in [(12, 40), (40, 12), (200, 6)]:
        X = rng.normal(size = shape)
        pca = PCA()
        ref = pca.fit_transform(X)
        scores, shares = _pca(X)
        k = min(shape) - 1
        assert np.allclose(scores[:, :k], ref[:, :k], atol = 1e-8)
        assert np.allclose(shares[:k], pca.explained_variance_ratio_[:k])


def test_logistic_fit_and_held_out_auc():
    from sklearn.linear_model import LogisticRegression
    from glycowork.glycan_data.stats import _logistic_fit, LogisticModel
    rng = np.random.default_rng(1)
    X, y = rng.normal(size = (30, 80)), np.r_[np.zeros(15), np.ones(15)]
    X[y == 1, :3] += 1.5
    s, Z = 2 * y - 1, np.column_stack([X, np.ones(30)])
    objective = lambda w, b: np.abs(w).sum() + abs(b) + np.logaddexp(0, -s * (X @ w + b)).sum()
    coef, intercept = _logistic_fit(X, y, l1 = True)
    # the penalty includes the intercept, so sklearn gets it as the column of ones in Z
    ref = LogisticRegression(l1_ratio = 1, solver = 'saga', fit_intercept = False, tol = 1e-8, max_iter = 100000, random_state = 0).fit(Z, y)
    assert abs(objective(coef, intercept) - objective(ref.coef_[0, :-1], ref.coef_[0, -1])) <= 1e-5
    coef, intercept = _logistic_fit(X[:, :3], y)
    ref = LogisticRegression(l1_ratio = 0, solver = 'lbfgs', fit_intercept = False, tol = 1e-10, max_iter = 100000).fit(Z[:, [0, 1, 2, -1]], y)
    assert np.allclose(np.r_[coef, intercept], ref.coef_[0], atol = 1e-4)
    model = LogisticModel(coef, intercept)
    assert model.predict_proba(X[:, :3]).shape == (30, 2) and set(model.predict(X[:, :3])) <= {0, 1}
    # noise has no held-out signal, whatever the training fit can do; a real difference keeps it
    glycans = [f'Gal(b1-{k})GlcNAc' for k in (3, 4)] + [f'Man(a1-{k})Man' for k in (2, 3, 6)] + [f'Fuc(a1-{k})GlcNAc' for k in (3, 4, 6)]
    noise = pd.DataFrame(rng.normal(size = (len(glycans), 20)), index = glycans, columns = [f's{k}' for k in range(20)])
    a, b = noise.columns[:10].tolist(), noise.columns[10:].tolist()
    assert multi_feature_scoring(noise, a, b, random_state = 0)[1] < 0.85
    signal = noise.copy()
    signal.loc[glycans[:3], b] += 3
    model, auc, selected = multi_feature_scoring(signal, a, b, random_state = 0)
    assert auc > 0.9 and set(selected) & set(glycans[:3])
    assert multi_feature_scoring(signal, a, b, random_state = 0)[1] == auc
    with pytest.raises(ValueError, match = "compares two groups"):
        multi_feature_scoring(noise, [1, 2, 3] * 6 + [1, 2], [])


def test_get_roc_two_labels_and_unmeasured_cells():
    df = pd.DataFrame({'glycan': ['Gal(b1-4)GlcNAc', 'Man(a1-6)Man', 'Fuc(a1-3)GlcNAc'], **{f's{k}': [10.0 + k * (k > 4) * 8, 20.0 - k % 2, 30.0 + k % 3] for k in range(10)}})
    res = get_roc(df, group1 = [0] * 5 + [1] * 5, group2 = [], impute = False, random_state = 0, transform = 'CLR')
    assert all(0 <= auc <= 1 for _, auc in res.values())
    assert all(auc >= 0.5 for _, auc in res.values())  # the best feature of a class ranks it above chance


def test_get_representative_substructures():
    # Create test data with both monosaccharides and disaccharides
    enrichment_df = pd.DataFrame({
        'motif': [
            'Gal',  # Monosaccharides
            'GlcNAc',
            'Neu5Ac',
            'Gal(b1-3)GalNAc',  # Disaccharides
            'Gal(b1-4)GlcNAc',
            'Neu5Ac(a2-6)Gal'
        ],
        'pval': [0.01, 0.015, 0.02, 0.03, 0.04, 0.045],
        'corr_pval': [0.02, 0.025, 0.03, 0.04, 0.045, 0.049],
        'effect_size': [2.0, 1.8, 1.5, 1.3, 1.2, 1.1]
    })
    results = get_representative_substructures(enrichment_df)
    assert isinstance(results, list)
    assert all(isinstance(x, str) for x in results)
    assert len(results) <= 10  # Function should return up to 10 structures
    # A parent motif is present in every glycan its children are, so its weight must not stack on top of theirs
    nested = ['Gal(b1-4)GlcNAc', 'Gal(b1-4)[Fuc(a1-3)]GlcNAc']
    dag = get_motif_dag(nested)
    hit = {m for m in nested if subgraph_isomorphism('Gal(b1-4)[Fuc(a1-3)]GlcNAc(b1-3)Gal', m)}
    assert len(hit) == 2 and sum(1 for m in hit if not (nx.descendants(dag, m) & hit)) == 1
    nested_df = pd.DataFrame(
        {'motif': nested, 'pval': [0.01, 0.01], 'corr_pval': [0.02, 0.02], 'effect_size': [2.0, 2.0]})
    out = get_representative_substructures(nested_df)
    assert out and not any(a != b and subgraph_isomorphism(b, a) for a in out for b in out)
    regex_df = pd.DataFrame({'motif': ['Terminal_LewisX', 'r[Fuc]{1}'], 'pval': [1e-5, 1e-4], 'corr_pval': [1e-4, 1e-3], 'significant': [True, True]})
    out = get_representative_substructures(regex_df)  # a glyco-regex is handed to the regex engine as is
    assert out and all('Fuc' in g for g in out)


def test_get_lectin_array():
    df = pd.DataFrame({
        'sample_id': ['sample1', 'sample2', 'sample3', 'sample4', 'sample5', 'sample6'],
        'ConA': [100, 110, 120, 500, 480, 520],
        'WGA': [200, 220, 210, 600, 580, 620],
        'SNA': [150, 140, 160, 450, 470, 430]
    })
    group1 = ['sample1', 'sample2', 'sample3']
    group2 = ['sample4', 'sample5', 'sample6']
    results = get_lectin_array(df, group1, group2)
    assert isinstance(results, pd.DataFrame)
    assert results['score'].notna().all() and results['significant'].all() and (results['corr p-val'] >= results['p-val']).all()
    # Every motif is tested on its own lectins: only those of ConA rise here, and only the motifs of ConA alone are called
    rng = np.random.default_rng(0)
    one = pd.DataFrame(rng.normal(size = (12, 5)), columns = ['ConA', 'WGA', 'SNA', 'PNA', 'AAL'])
    one.loc[6:, 'ConA'] += 8
    one.insert(0, 'sample_id', [f'sample{i}' for i in range(12)])
    called = get_lectin_array(one, group1 = list(range(6)), group2 = list(range(6, 12))).set_index('lectin(s)')['significant']
    assert called['ConA'].all() and not called[[x for x in called.index if 'ConA' not in x]].any()
    results = get_lectin_array(df, [1, 2, 3], [4, 5, 6])
    assert results.equals(get_lectin_array(df, group1 = [0, 1, 2], group2 = [3, 4, 5]))
    # 0-based indices whose first entry is 1 are not shifted, which swapped the groups and sent -1 to the last sample
    alternating = df.iloc[[0, 3, 1, 4, 2, 5]].reset_index(drop = True)
    assert get_lectin_array(alternating, group1 = [0, 2, 4], group2 = [1, 3, 5]).equals(get_lectin_array(alternating, group1 = [1, 3, 5], group2 = [0, 2, 4]).assign(change = lambda x: x['change'].map({'up': 'down', 'down': 'up'})))
    with pytest.raises(ValueError):
        get_lectin_array(df, group1 = [0, 1, 2], group2 = [3, 4, 6])
    assert get_lectin_array(df, group1 = group1, group2 = group2, transform = 'log2')['score'].notna().all()
    with pytest.raises(ValueError, match = 'log-transformed already'):  # log2 of a negative was NaN, on which KMeans raised
        get_lectin_array(df.assign(ConA = np.log2(df['ConA']) - 7), group1 = group1, group2 = group2, transform = 'log2')
    # A lectin array has its samples in the rows, so the contrasts are read off the index
    gdf = GlycoDataFrame(df, contrasts = {f'sample{i}': ('ctrl' if i < 4 else 'case') for i in range(1, 7)})
    assert 'score' in get_lectin_array(gdf).columns
    with pytest.raises(ValueError):
        get_lectin_array(df)
    # A blank trailing row and a lectin measured once in a group (no effect size) no longer reach KMeans as NaN
    gappy = pd.concat([df.astype({'WGA': float}), pd.DataFrame([[np.nan] * 4], columns = df.columns)], ignore_index = True)
    gappy.loc[4:5, 'WGA'] = np.nan
    res = get_lectin_array(gappy, group1 = group1, group2 = group2)
    assert res['score'].notna().all() and not res['lectin(s)'].str.contains('WGA').any()
    assert get_lectin_array('bacteria_PMID20973590', group1 = [0, 1], group2 = [2, 3])['score'].notna().all()
    with pytest.raises(ValueError, match = 'log2'):
        get_lectin_array('bacteria_PMID20973590', group1 = [0, 1], group2 = [2, 3], transform = 'CLR')
    # A formula compares any cells of a linear model: '~ group' is the call by groups, a covariate or subject adjusts the effect, and a term of several df gives partial omega squared
    meta = pd.DataFrame({'group': pd.Categorical(['ctrl'] * 3 + ['case'] * 3, categories = ['ctrl', 'case']), 'batch': pd.Categorical(['x', 'y', 'x', 'y', 'x', 'y'])}, index = df['sample_id'])
    assert get_lectin_array(df, metadata = meta, formula = '~ group').equals(results := get_lectin_array(df, group1 = group1, group2 = group2))
    numbered = GlycoDataFrame(df.assign(sample_id = range(101, 107)), contrasts = {101 + i: 'ctrl' if i < 3 else 'case' for i in range(6)})
    assert get_lectin_array(numbered, metadata = meta.set_axis(range(101, 107)), formula = '~ group').equals(results)
    adjusted = get_lectin_array(df, metadata = meta, formula = '~ group + batch')
    assert adjusted.attrs['test'] == 'moderated t-test of group' and set(adjusted['motif']) == set(results['motif'])
    three = meta.assign(group = pd.Categorical(['a', 'a', 'b', 'b', 'c', 'c']))
    assert (get_lectin_array(df, metadata = three, formula = '~ group')['change'] == 'different').all()
    with pytest.raises(ValueError, match = 'replaces group1'):
        get_lectin_array(df, group1 = group1, group2 = group2, metadata = meta, formula = '~ group')
    with pytest.raises(ValueError, match = 'compares groups'):
        get_lectin_array(df, metadata = meta.assign(age = [30.0, 41, 52, 33, 47, 60]), formula = '~ age')


@pytest.mark.parametrize("extension", ["csv", "xlsx"])
def test_get_lectin_array_ec_file_extension(extension, tmp_path):
    df = pd.DataFrame({
        'sample_id': ['sample1', 'sample2', 'sample3', 'sample4', 'sample5', 'sample6'],
        'ConA': [100, 110, 120, 500, 480, 520],
        'WGA': [200, 220, 210, 600, 580, 620],
        'SNA': [150, 140, 160, 450, 470, 430]
    })
    group1 = ['sample1', 'sample2', 'sample3']
    group2 = ['sample4', 'sample5', 'sample6']
    filepath = tmp_path / f"df.{extension}"
    if extension == "csv":
        df.to_csv(filepath, index = False)
    else:
        df.to_excel(filepath, index = False)
    results = get_lectin_array(str(filepath), group1, group2)
    assert isinstance(results, pd.DataFrame)
    assert 'score' in results.columns


def test_get_lectin_array_ec_duplicate():
    df = pd.DataFrame({
        'sample_id': ['sample1', 'sample2', 'sample3', 'sample4', 'sample5', 'sample6', 'sample6'],
        'ConA': [100, 110, 120, 500, 480, 520, 520],
        'WGA': [200, 220, 210, 600, 580, 620, 620],
        'SNA': [150, 140, 160, 450, 470, 430, 430]
    })
    df = pd.concat([df, pd.DataFrame({
        'sample_id': ['sample1', 'sample2', 'sample3', 'sample4', 'sample5', 'sample6', 'sample6'],
        'WGA': [170, 200, 240, 700, 480, 630, 580],
    })], axis=1)
    group1 = ['sample1', 'sample2', 'sample3']
    group2 = ['sample4', 'sample5', 'sample6']
    with pytest.raises(ValueError):
        get_lectin_array(df, group1, group2)


def test_get_lectin_array_ec_no_group2():
    df = pd.DataFrame({
        'sample_id': ['sample1', 'sample2', 'sample3', 'sample4', 'sample5', 'sample6'],
        'ConA': [100, 110, 120, 500, 480, 520],
        'WGA': [200, 220, 210, 600, 580, 620],
        'SNA': [150, 140, 160, 450, 470, 430]
    })
    group1 = ['treatment', 'treatment', 'treatment', 'control', 'control', 'control']
    results = get_lectin_array(df, group1, None)
    assert isinstance(results, pd.DataFrame)
    assert 'score' in results.columns
    with pytest.raises(ValueError, match = "5 group labels were given for 6 samples"):
        get_lectin_array(df, group1 = group1[:5])
    with pytest.raises(ValueError, match = r"Samples \['sample7'\] are not in the input"):  # was a bare KeyError
        get_lectin_array(df, group1 = ['sample1', 'sample2', 'sample7'], group2 = ['sample4', 'sample5', 'sample6'])


@pytest.fixture
def simple_glycans():
    return [
        "Gal(b1-4)Glc-ol",
        "Gal(b1-4)GlcNAc-ol",
        "Neu5Ac(a2-3)[Neu5Ac(a2-6)]Gal(b1-4)Glc-ol",
        "Gal(b1-4)GlcNAc(b1-3)Gal(b1-4)Glc-ol"
    ]


# Records the figures that would be shown, which costs no rendering; the first argument of each call is the figure
@pytest.fixture(autouse=True)
def mock_show():
    with patch('viscose.Figure.show', autospec = True) as show:
        yield show


# Sample data fixtures
@pytest.fixture
def sample_df():
    data = {
        'glycan': ['Man(a1-3)[Man(a1-6)]Man(b1-4)GlcNAc(b1-4)GlcNAc',
                   'Man(a1-2)Man(a1-3)[Man(a1-6)Man(a1-6)]Man(b1-4)GlcNAc(b1-4)GlcNAc',
                   'Man(a1-2)Man(a1-2)Man(a1-3)[Man(a1-2)Man(a1-3)[Man(a1-2)Man(a1-6)]Man(a1-6)]Man(b1-4)GlcNAc(b1-4)GlcNAc'],
        'sample1': [10.0, 20.0, 30.0],
        'sample2': [15.0, 25.0, 35.0],
        'sample3': [12.0, 22.0, 32.0]
    }
    return pd.DataFrame(data)


@pytest.fixture
def sample_abundance_df():
    data = {
        'sample1': [0.2, 0.3, 0.5],
        'sample2': [0.25, 0.35, 0.4],
        'sample3': [0.3, 0.3, 0.4]
    }
    index = ['Man3GlcNAc2', 'Man5GlcNAc2', 'Man9GlcNAc2']
    return pd.DataFrame(data, index=index)


@pytest.fixture
def sample_diff_expr_results():
    data = {
        'Glycan': ['Man3GlcNAc2', 'Man5GlcNAc2', 'Man9GlcNAc2'],
        'Mean abundance': [0.3, 0.35, 0.4],
        'Log2FC': [1.5, -0.5, 0.8],
        'Effect size': [0.6, -0.3, 0.4],
        'p-val': [0.01, 0.04, 0.002],
        'corr p-val': [0.03, 0.06, 0.006]
    }
    return pd.DataFrame(data)


def test_get_coverage_basic(sample_df):
    """Test basic functionality of get_coverage"""
    with patch('viscose.Figure.save') as mock_savefig:
        get_coverage(sample_df)
        mock_savefig.assert_not_called()


def test_get_coverage_with_filepath(sample_df):
    """Test get_coverage with filepath saving"""
    with patch('viscose.Figure.save') as mock_savefig:
        get_coverage(sample_df, filepath='test.png')
        mock_savefig.assert_called_once()


def test_get_ma_basic(sample_diff_expr_results, mock_show):
    """Test basic functionality of get_ma"""
    with patch('viscose.Figure.save') as mock_savefig:
        get_ma(sample_diff_expr_results)
        mock_savefig.assert_not_called()
    # Per-glycosite results (glycoproteomics) carry no Log2FC, so the glycoforms they were built from are plotted instead of raising a KeyError
    get_ma(get_differential_expression('human_milk_N_PMID34087070', random_state = 0))
    assert sum(len(a['x']) for a in mock_show.call_args[0][0].axes[0].artists if a['kind'] == 'points') > 0


def test_get_ma_with_filepath(sample_diff_expr_results):
    """Test get_ma with filepath saving"""
    with patch('viscose.Figure.save') as mock_savefig:
        get_ma(sample_diff_expr_results, filepath='test.png')
        mock_savefig.assert_called_once()


def test_get_ma_with_custom_thresholds(sample_diff_expr_results):
    """Test get_ma with custom thresholds"""
    with patch('viscose.Figure.save') as mock_savefig:
        get_ma(sample_diff_expr_results, log2fc_thresh = 2, sig_thresh = 0.01)
        mock_savefig.assert_not_called()
        # Without an explicit threshold the sample-size-adjusted alpha the analysis stamped is used, so MA and volcano agree
        stamped = sample_diff_expr_results.copy()
        stamped.attrs['alpha'] = 0.01
        get_ma(stamped)
        mock_savefig.assert_not_called()


def test_get_volcano_basic(sample_diff_expr_results, mock_show):
    """Test basic functionality of get_volcano"""
    with patch('viscose.Figure.save') as mock_savefig:
        get_volcano(sample_diff_expr_results, n = 6, annotate_volcano = False)
        mock_savefig.assert_not_called()
    # significant glycans are labeled with their SNFG drawings, which viscose places itself, and the figure is shown as any other
    mock_show.reset_mock()
    get_volcano(sample_diff_expr_results)
    mock_show.assert_called_once()
    notes = [a for a in mock_show.call_args[0][0].axes[0].artists if a['kind'] == 'text']
    assert notes and all(a['glyph'] == 'glycan' and a['spread'] for a in notes)
    # Up and down take the palette's two hues, and a threshold of 1 leaves the others pale
    get_volcano(sample_diff_expr_results, x_thresh = 1, annotate_volcano = False)
    fig = mock_show.call_args[0][0]
    points = [a for a in fig.axes[0].artists if a['kind'] == 'points']
    assert fig.pal.name == 'aura' and [a['rgb'] for a in points] == [fig.pal.color(c) for c in ('a3', 'b1', 'a1')]
    assert [len(a['x']) for a in points] == [2, 0, 1]
    # Extra arguments go to viscose, and what it does not know says so
    get_volcano(sample_diff_expr_results, annotate_volcano = False, s = 40, alpha = 0.5, marker = 's')
    assert mock_show.call_args[0][0].axes[0].artists[0]['s'] == 40
    with pytest.raises(TypeError, match = "'linewidth'.*takes s, alpha"):
        get_volcano(sample_diff_expr_results, annotate_volcano = False, linewidth = 1)
    # highlight keeps the named glycans in full shade
    get_volcano(sample_diff_expr_results, annotate_volcano = False, highlight = ['Man5GlcNAc2'])
    assert 'Man5GlcNAc2' in mock_show.call_args[0][0].axes[0]._focus
    # the alt text names what the points are: compositions are glycans, protein_site_glycan IDs glycoforms
    get_volcano(sample_diff_expr_results.assign(Glycan = ['H3N2', 'H5N2', 'H9N2']), annotate_volcano = False)
    assert mock_show.call_args[0][0].alt_text.startswith('Volcano plot of 3 glycans, Log2FC against -log10 corrected p. 2 up and 0 down')
    get_volcano(sample_diff_expr_results.assign(Glycan = ['P01857_297_H3N4', 'P01857_297_H4N4', 'P01857_297_H5N4']), annotate_volcano = False)
    assert mock_show.call_args[0][0].alt_text.startswith('Volcano plot of 3 glycoforms')


def test_get_volcano_with_filepath(sample_diff_expr_results):
    """Test get_volcano with filepath saving"""
    with patch('viscose.Figure.save') as mock_savefig:
        get_volcano(sample_diff_expr_results, filepath = 'test.png', annotate_volcano = False)
        mock_savefig.assert_called_once()


def test_get_volcano_with_custom_thresholds(sample_diff_expr_results):
    """Test get_volcano with custom thresholds"""
    with patch('viscose.Figure.save') as mock_savefig:
        get_volcano(sample_diff_expr_results, y_thresh = 0.01, x_thresh = 1.0, annotate_volcano = False)
        mock_savefig.assert_not_called()


def test_get_volcano_with_effect_size(sample_diff_expr_results, mock_show):
    """Test get_volcano using effect size instead of Log2FC"""
    with patch('viscose.Figure.save') as mock_savefig:
        get_volcano(sample_diff_expr_results, x_metric = 'Effect size', annotate_volcano = False)
        mock_savefig.assert_not_called()
    # Glycoproteomics results come per glycosite, without a Log2FC, so the default falls back to the effect size instead of a KeyError
    sites = get_differential_expression('human_milk_N_PMID34087070', random_state = 0)
    assert 'Log2FC' not in sites.columns
    get_volcano(sites, annotate_volcano = False)
    # a glycosite names no glycan, so its label stays text
    get_volcano(sites, x_thresh = 0)
    notes = [a for a in mock_show.call_args[0][0].axes[0].artists if a['kind'] == 'text']
    assert notes and {a['s'] for a in notes} <= set(sites['Glycosite'])
    # An underflowed corrected p-value of 0 is drawn at the most significant finite height instead of at -log10(0) = inf
    zero_p = sample_diff_expr_results.copy()
    zero_p.loc[zero_p.index[0], 'corr p-val'] = 0.0
    with warnings.catch_warnings():
        warnings.simplefilter('error', RuntimeWarning)
        get_volcano(zero_p, annotate_volcano = False)
    assert all(np.isfinite(a['y']).all() for a in mock_show.call_args[0][0].axes[0].artists if a['kind'] == 'points')


def test_get_meta_analysis_fixed():
    """Test meta-analysis with fixed effects model"""
    effect_sizes = [0.5, 0.3, 0.7]
    variances = [0.1, 0.15, 0.08]
    combined_effect, p_value = get_meta_analysis(effect_sizes, variances, model='fixed')
    assert isinstance(combined_effect, float)
    assert isinstance(p_value, float)
    assert 0 <= p_value <= 1
    # ignoring between-study variance can only make the pooled estimate look more certain than the random-effects one
    heterogeneous = ([-2.0, 0.0, 2.0], [0.01, 0.01, 0.01])
    assert meta_analysis(*heterogeneous, model = 'fixed')['se'] < meta_analysis(*heterogeneous, model = 'random')['se']
    with patch('viscose.Figure.save') as mock_savefig:
        get_meta_analysis(effect_sizes, variances, model = 'fixed', filepath = 'meta.png', title = 'Pooled')
        mock_savefig.assert_called_once()


def test_get_meta_analysis_random():
    """Test meta-analysis with random effects model"""
    effect_sizes = [0.5, 0.3, 0.7]
    variances = [0.1, 0.15, 0.08]
    combined_effect, p_value = get_meta_analysis(effect_sizes, variances, model='random')
    assert isinstance(combined_effect, float)
    assert isinstance(p_value, float)
    assert 0 <= p_value <= 1
    full = get_meta_analysis(effect_sizes, variances, model = 'random', full_output = True)
    assert np.isclose(full['effect'], combined_effect) and np.isclose(full['p_val'], p_value)
    assert full['k'] == 3 and full['Q_df'] == 2 and full['tau2'] >= 0 and 0 <= full['I2'] <= 100
    assert full['ci_low'] < full['effect'] < full['ci_high'] and np.isclose(sum(full['weights']), 1)
    assert len(full['leave_one_out']) == 3 and all(loo['k'] == 2 for loo in full['leave_one_out'])
    homogeneous = meta_analysis([0.5, 0.5, 0.5], [0.1, 0.1, 0.1], model = 'random')
    assert homogeneous['tau2'] == 0 and homogeneous['I2'] == 0 and np.isclose(homogeneous['effect'], 0.5)
    heterogeneous = meta_analysis([-2.0, 0.0, 2.0], [0.01, 0.01, 0.01], model = 'random')
    assert heterogeneous['tau2'] > 0 and heterogeneous['I2'] > 75 and heterogeneous['Q_p_val'] < 0.05


def test_get_meta_analysis_with_study_names():
    """Test meta-analysis with study names"""
    effect_sizes = [0.5, 0.3, 0.7]
    variances = [0.1, 0.15, 0.08]
    study_names = ['Study1', 'Study2', 'Study3']
    with patch('viscose.Figure.save') as mock_savefig:
        get_meta_analysis(effect_sizes, variances, study_names = study_names, filepath = 'test.png')
        mock_savefig.assert_called_once()
        get_meta_analysis(effect_sizes, variances, filepath = 'test.png')  # study names default to Study 1..k
        assert mock_savefig.call_count == 2


def test_get_meta_analysis_invalid_model():
    """Test meta-analysis with invalid model specification"""
    effect_sizes = [0.5, 0.3, 0.7]
    variances = [0.1, 0.15, 0.08]
    with pytest.raises(ValueError):
        get_meta_analysis(effect_sizes, variances, model='invalid')
    with pytest.raises(ValueError):
        meta_analysis(effect_sizes, variances, model = 'invalid')


def test_get_meta_analysis_mismatched_lengths():
    """Test meta-analysis with mismatched effect sizes and variances"""
    effect_sizes = [0.5, 0.3, 0.7]
    variances = [0.1, 0.15]
    with pytest.raises(ValueError):
        get_meta_analysis(effect_sizes, variances)
    with pytest.raises(ValueError, match = "3 effect sizes for 2 variances"):
        meta_analysis(effect_sizes, variances)


def test_plot_embeddings_basic(mock_show):
    """Test basic functionality of plot_embeddings"""
    glycans = ['Man3GlcNAc2', 'Man5GlcNAc2', 'Man9GlcNAc2']
    emb = pd.DataFrame(np.random.rand(3, 10))
    with patch('viscose.Figure.save') as mock_savefig:
        plot_embeddings(glycans, emb)
        mock_savefig.assert_not_called()
        plot_embeddings(glycans, emb, title = 'Embeddings')
        assert mock_show.call_args[0][0].axes[0].title_text == 'Embeddings'
    # palette names a viscose palette, and extra arguments go to viscose
    plot_embeddings(glycans, emb = emb, palette = 'poster', s = 50)
    assert mock_show.call_args[0][0].pal.name == 'poster' and mock_show.call_args[0][0].axes[0].artists[0]['s'] == 50
    with pytest.raises(ValueError, match = 'colorblind'):
        plot_embeddings(glycans, emb = emb, palette = 'colorblind')
    with pytest.raises(TypeError, match = "'legend'"):
        plot_embeddings(glycans, emb = emb, legend = False)
    # Plotting never brings matplotlib or seaborn back
    code = "import sys, glycowork.motif.analysis, glycowork.network.biosynthesis; sys.exit(any(m in sys.modules for m in ('matplotlib', 'seaborn')))"
    assert subprocess.run([sys.executable, '-c', code]).returncode == 0
    # Without embeddings, the glycans are embedded with the pretrained SweetNet, which has no stored table to outgrow: these three are not in the old one, the last one has glycoletters outside lib
    try:
        with patch('viscose.Figure.save'):
            plot_embeddings(['Gal(b1-3)[Fuc(a1-4)]GlcNAc(b1-2)Man(a1-3)[Man(a1-3/6)Man(a1-6)][Xyl(b1-2)]Man(b1-4)GlcNAc(b1-4)[Fuc(a1-3)]GlcNAc',
                             'Neu5Ac(a2-3)Gal(b1-?)GalNAc(b1-4)[Neu5Gc(a2-8)Neu5Ac(a2-3)]Gal(b1-4)Glc1Cer',
                             'GlcN(a1-4)GlcAN(a1-4)Kdo(?2-5)[Kdo(a2-4)]Kdo(a2-6)GlcN4P(b1-6)GlcN1P'])
        assert mock_show.call_args[0][0].axes[0].artists[0]['x'].shape == (3,)
    except (LocalEntryNotFoundError, HfHubHTTPError) as e:
        pytest.skip(f"HuggingFace Hub unavailable: {e}")


def test_plot_embeddings_with_labels():
    """Test plot_embeddings with group labels"""
    glycans = ['Man3GlcNAc2', 'Man5GlcNAc2', 'Man9GlcNAc2']
    emb = pd.DataFrame(np.random.rand(3, 10))
    labels = ['A', 'B', 'A']
    with patch('viscose.Figure.save') as mock_savefig:
        plot_embeddings(glycans, emb, label_list=labels)
        mock_savefig.assert_not_called()


def test_plot_embeddings_with_shape_feature():
    """Test plot_embeddings with shape feature"""
    glycans = ['Man3GlcNAc2', 'Man5GlcNAc2', 'Man9GlcNAc2']
    emb = pd.DataFrame(np.random.rand(3, 10))
    with patch('viscose.Figure.save') as mock_savefig:
        plot_embeddings(glycans, emb, shape_feature='Man')
        mock_savefig.assert_not_called()


def test_plot_embeddings_with_filepath(tmp_path):
    """Test plot_embeddings with file saving"""
    glycans = ['Man3GlcNAc2', 'Man5GlcNAc2', 'Man9GlcNAc2']
    emb = pd.DataFrame(np.random.rand(3, 10))
    filepath = tmp_path / "test.png"
    with patch('viscose.Figure.save') as mock_savefig:
        plot_embeddings(glycans, emb, filepath=str(filepath))
        mock_savefig.assert_called_once()


def test_get_pval_distribution(tmp_path):
    """Test plot_embeddings with file saving"""
    df = pd.DataFrame(np.random.rand(3, 1), columns=['p-val'])
    filepath = tmp_path / "test.png"
    with patch('viscose.Figure.save') as mock_savefig:
        get_pval_distribution(df, filepath=str(filepath))
        mock_savefig.assert_called_once()


@pytest.fixture
def sample_time_series_df():
    data = {
        'glycan': ['Man3GlcNAc2', 'Man5GlcNAc2', 'Man9GlcNAc2'],
        'T1_h0_r1': [10, 20, 30],
        'T1_h4_r1': [15, 25, 35],
        'T1_h8_r1': [12, 22, 32],
        'T1_h0_r2': [11, 21, 31],
        'T1_h4_r2': [14, 24, 34],
        'T1_h8_r2': [13, 23, 33]
    }
    return pd.DataFrame(data)


@pytest.fixture
def sample_glycoshift_df():
    data = {
        'protein_site_composition': ['ProtA_123_Man3GlcNAc2', 'ProtA_123_Man5GlcNAc2', 'ProtB_456_Man3GlcNAc2'],
        'sample1': [10, 20, 30],
        'sample2': [15, 25, 35],
        'sample3': [12, 22, 32],
        'sample4': [11, 21, 31]
    }
    return pd.DataFrame(data)


def test_characterize_monosaccharide_basic():
    """Test basic functionality of characterize_monosaccharide"""
    with patch('viscose.Figure.save') as mock_savefig:
        characterize_monosaccharide('Man', rank = "Class", focus = "Actinopterygii")
        mock_savefig.assert_not_called()
    with pytest.raises(ValueError):
        characterize_monosaccharide('Man', mode = 'nonsense')
    with pytest.raises(ValueError):  # rank without focus does not say what to keep
        characterize_monosaccharide('Man', rank = "Class")
    with pytest.raises(ValueError, match = 'never occurs'):  # a misspelling has nothing to characterize
        characterize_monosaccharide('Neu5Gx')


def test_characterize_monosaccharide_with_custom_df(sample_df):
    """Test characterize_monosaccharide with custom DataFrame"""
    with patch('viscose.Figure.save') as mock_savefig:
        characterize_monosaccharide('Man', df=sample_df, thresh=1)
        mock_savefig.assert_not_called()


def test_characterize_monosaccharide_with_bond_mode():
    """Test characterize_monosaccharide in bond mode"""
    with patch('viscose.Figure.save') as mock_savefig:
        characterize_monosaccharide('a1-3', mode='bond', rank="Class", focus="Actinopterygii")
        mock_savefig.assert_not_called()


def test_characterize_monosaccharide_with_modifications():
    """Test characterize_monosaccharide with modifications enabled"""
    with patch('viscose.Figure.save') as mock_savefig:
        characterize_monosaccharide('Man', modifications=True, rank="Class", focus="Actinopterygii")
        characterize_monosaccharide('a1-3', mode = 'bond', rank = "Class", focus = "Actinopterygii")
        characterize_monosaccharide('Gal', modifications = True, rank = "Kingdom", focus = "Animalia", thresh = 5)
        mock_savefig.assert_not_called()


def test_get_heatmap_basic(sample_df):
    """Test basic functionality of get_heatmap"""
    result = get_heatmap(sample_df)
    # Add tests for return_plot=True
    result_with_plot = get_heatmap(sample_df, return_plot = True)
    assert result_with_plot is not None
    # Axis labels belong to the heatmap, not the colorbar
    assert (result_with_plot[0].axes[0].xlabel, result_with_plot[0].axes[0].ylabel) == ('Samples', 'Glycans')
    # Magnitudes take the palette's sequential scale; extra arguments go to viscose, and what it does not know says so
    assert result_with_plot[0].axes[0]._scale['cmap'] == 'sequential'
    fig, _, _ = get_heatmap(sample_df, figsize = (5, 5), yticklabels = 1, xticklabels = False, metric = 'cityblock', method = 'complete', return_plot = True)
    assert fig._base == (360, 360) and fig.axes[0]._xtl is None and fig.axes[0].show_all == (False, True)
    # rows naming glycans are drawn as SNFGs, unless glyphs = False
    assert [ax._tick_opts['y'].get('glyphs') for ax in fig.axes if ax._tick_opts['y'].get('glyphs')] == ['glycan']
    fig, _, _ = get_heatmap(sample_df, glyphs = False, return_plot = True)
    assert not any(ax._tick_opts[axis].get('glyphs') for ax in fig.axes for axis in 'xy')
    with pytest.raises(TypeError, match = "'linewidths'.*takes figsize"):
        get_heatmap(sample_df, linewidths = 0.5)
    with pytest.raises(ValueError, match = "'vlag'"):
        get_heatmap(sample_df, cmap = 'vlag')
    # Add test for filepath saving
    result_with_save = get_heatmap(sample_df, filepath="test.png")
    presence_df = pd.DataFrame({
        'glycan': [
            'Glc(a1-2)Gal',
            'Man(a1-3)Man',
            'Fuc(a1-2)Gal',
            'Xyl(b1-2)Man'
        ],
        'Fabaceae': [1, 2, 1, 0],
        'Fagaceae': [0, 1, 0, 0],
        'Polygalaceae': [0, 0, 1, 0],
        'Quillajaceae': [0, 0, 0, 1]
    }).set_index('glycan')
    result_presence = get_heatmap(presence_df, datatype='presence')
    result_presence = get_heatmap(presence_df, datatype='presence', motifs=True, feature_set=['exhaustive'])
    try:
        result = get_heatmap(sample_df, motifs=True, feature_set=['custom'])
        return False
    except ValueError:
        pass
    df_renamed = sample_df.rename(columns = {'glycan': 'glycan_id'})
    get_heatmap(df_renamed)
    df_transposed = sample_df.set_index('glycan').T
    get_heatmap(df_transposed)
    assert get_heatmap(sample_df, title = 'Heatmap', return_plot = True)[0]._title == 'Heatmap'


def test_get_distance_matrix(sample_df):
    """Test get_distance_matrix against the manual quantify_motifs -> clr_transformation -> calculate_distance_matrix route"""
    dm = get_distance_matrix(sample_df)
    assert dm.shape == (3, 3) and list(dm.columns) == ['sample1', 'sample2', 'sample3']
    assert np.allclose(dm.values, dm.values.T) and np.allclose(np.diag(dm), 0)
    dm_features = get_distance_matrix(sample_df, dist_func = 'cosine', compare = 'features', transform = '')
    assert list(dm_features.index) == sample_df['glycan'].tolist()
    motif_df = clr_transformation(quantify_motifs(sample_df, feature_set = ['exhaustive']) + 1e-7, [], [], gamma = 0)
    manual = calculate_distance_matrix(motif_df.to_dict(orient = 'list'), lambda x, y: np.linalg.norm(np.subtract(x, y)))
    assert np.allclose(get_distance_matrix(sample_df, motifs = True, feature_set = ['exhaustive']).values, manual.values)
    assert get_distance_matrix(sample_df.set_index('glycan').T, transform = 'ALR').shape == (3, 3)
    comp_df = pd.DataFrame({'glycan': ['Hex5HexNAc4', 'Hex5HexNAc4Neu5Ac1', 'Hex3HexNAc4dHex1'], 's1': [10.0, 20.0, 5.0], 's2': [15.0, 25.0, 4.0], 's3': [12.0, 22.0, 9.0]})
    assert list(get_distance_matrix(comp_df, transform = None).columns) == ['s1', 's2', 's3']
    assert list(get_heatmap(comp_df, return_plot = True)[1]) == ['s1', 's2', 's3']
    # Sample names with brackets outnumbering the glycans must not flip a frame whose glycan column is named
    bracket_df = sample_df.copy()
    for k in range(4):
        bracket_df[f'KO (clone {k})'] = [11.0 + k, 21.0, 31.0]
    assert get_distance_matrix(bracket_df).shape == (7, 7)
    assert list(get_heatmap(bracket_df, return_plot = True)[2].index) == sample_df['glycan'].tolist()
    for kwargs in [{'compare': 'rows'}, {'transform': 'log'}, {'dist_func': 'not_a_metric'}]:
        with pytest.raises(ValueError):
            get_distance_matrix(sample_df, **kwargs)


def test_get_heatmap_dist_func(sample_df):
    """Test get_heatmap clustering with a custom distance"""
    g, _, _ = get_heatmap(sample_df, transform = 'CLR', dist_func = 'euclidean', return_plot = True)
    assert sorted(g.row_order) == [0, 1, 2] and sorted(g.col_order) == [0, 1, 2]
    # Signed values diverge from 0, symmetrically
    assert g.axes[0]._scale['cmap'] == 'diverging' and np.isclose(g.axes[0]._scale['lo'], -g.axes[0]._scale['hi'])
    get_heatmap(sample_df, dist_func = lambda x, y: np.abs(x - y).sum(), method = 'complete', return_plot = True)
    # Neighbors sit closer than in scipy's unordered tree; a scipy metric viscose lacks still works, and an unknown name raises
    from scipy.cluster.hierarchy import leaves_list, linkage
    from scipy.spatial.distance import pdist, squareform
    many = pd.DataFrame(np.random.default_rng(3).gamma(1.0, 1.0, (12, 6)), columns = [f'sample{k}' for k in range(6)])
    many.insert(0, 'glycan', [f'Gal(b1-{k})GlcNAc' for k in range(3, 15)])
    g, _, d = get_heatmap(many, dist_func = 'braycurtis', return_plot = True)
    dist = squareform(pdist(d.values, 'braycurtis'))
    cost = lambda order: dist[order[:-1], order[1:]].sum()
    assert cost(g.row_order) < cost(list(leaves_list(linkage(pdist(d.values, 'braycurtis'), 'average'))))
    get_heatmap(many, dist_func = 'jaccard', return_plot = True)
    empty = pd.concat([many, pd.DataFrame({'glycan': ['Neu5Ac(a2-3)Gal'], **{f'sample{k}': [0.0] for k in range(6)}})], ignore_index = True)
    for metric in ('cosine', 'jensenshannon'):
        assert 'Neu5Ac(a2-3)Gal' not in get_heatmap(empty, dist_func = metric, return_plot = True)[2].index
    with pytest.raises(ValueError):
        get_heatmap(sample_df, dist_func = 'not_a_metric')


def test_get_pcoa(sample_df):
    """Test PCoA from abundances and from a precomputed distance matrix"""
    df = sample_df.copy()
    df['sample4'], df['sample5'], df['sample6'] = [30.0, 20.0, 10.0], [35.0, 25.0, 12.0], [28.0, 22.0, 9.0]
    groups = [1, 1, 1, 2, 2, 2]
    with patch('viscose.Figure.save') as mock_savefig:
        coords = get_pcoa(df, groups = groups, permutations = 99, random_state = 42)
        mock_savefig.assert_not_called()
    dm = get_distance_matrix(df)
    assert list(coords.index) == list(dm.columns) and 'permanova' in coords.attrs
    recon = np.sqrt(((coords.values[:, None, :] - coords.values[None, :, :]) ** 2).sum(axis = 2))
    assert np.allclose(recon, dm.values)
    assert np.allclose(np.abs(get_pcoa(dm, groups = groups, permutations = 99, random_state = 42).values), np.abs(coords.values))
    get_pcoa(df, dist_func = 'braycurtis', transform = '')
    with pytest.raises(ValueError):
        get_pcoa(df, groups = [1, 2])
    with pytest.raises(ValueError, match = 'principal coordinates carry variance'):  # three glycans leave only two axes
        get_pcoa(df, pco_y = 9)
    labelled = GlycoDataFrame(df, contrasts = {'sample1': 'a', 'sample2': 'a', 'sample3': 'a', 'sample4': 'b', 'sample5': 'b'})
    with patch('viscose.Figure.save') as mock_savefig:
        from_contrasts = get_pcoa(labelled, title = 'PCoA', filepath = 'pcoa.png', permutations = 9)
        mock_savefig.assert_called_once()
    assert list(from_contrasts.index) == ['sample1', 'sample2', 'sample3', 'sample4', 'sample5']  # sample6 carries no contrast label


def test_get_heatmap_with_motifs(sample_df):
    """Test get_heatmap with motif analysis"""
    result = get_heatmap(sample_df, motifs=True)


def test_get_heatmap_with_transform(sample_df):
    """Test get_heatmap with data transformation"""
    result = get_heatmap(sample_df, transform='CLR')
    result_alr = get_heatmap(sample_df, transform='ALR')


def test_get_heatmap_with_custom_feature_set(sample_df):
    """Test get_heatmap with custom feature set"""
    result = get_heatmap(sample_df, motifs=True, feature_set=['known'], show_all=True)


def test_get_pca_basic(sample_df):
    """Test basic functionality of get_pca"""
    groups = [1, 1, 1]
    with patch('viscose.Figure.save') as mock_savefig:
        get_pca(sample_df, groups, transform="CLR")
        get_pca(sample_df, groups, transform="ALR")
        mock_savefig.assert_not_called()
    labelled = GlycoDataFrame(sample_df, contrasts = {'sample1': 'a', 'sample2': 'b'})  # groups come from the contrasts, the unlabelled sample3 is dropped
    with patch('viscose.Figure.save') as mock_savefig:
        get_pca(labelled, title = 'PCA', filepath = 'pca.png')
        get_pca(sample_df, groups, eigenvalues = True, title = 'PCA', filepath = 'pca.png')
        assert mock_savefig.call_count == 2
    # Glycans in the index of a wide frame (one block per column) are moved back without a fragmentation warning
    with warnings.catch_warnings():
        warnings.simplefilter('error', pd.errors.PerformanceWarning)
        get_pca(pd.DataFrame(glycomics_data_loader.human_serum_ovarian_N_PMID41366864).set_index('glycan'))


def test_get_pca_with_metadata(sample_df):
    """Test get_pca with metadata DataFrame"""
    metadata = pd.DataFrame({'id': ['sample1', 'sample2', 'sample3'],
                           'group': ['A', 'A', 'B']})
    with patch('viscose.Figure.save') as mock_savefig:
        get_pca(sample_df, metadata)
        mock_savefig.assert_not_called()
    # a metadata column 'sample' must not join against the sample names the points carry, which left no point to plot
    with patch('viscose.axes.Axes.scatter', autospec = True) as mock_scatter:
        get_pca(sample_df, metadata.assign(sample = ['p1', 'p2', 'p3']), color = 'group')
    assert len(mock_scatter.call_args[0][1]) == 3


def test_get_pca_with_motifs(sample_df):
    """Test get_pca with motif analysis"""
    groups = [1, 1, 1]
    with patch('viscose.Figure.save') as mock_savefig:
        get_pca(sample_df, groups, motifs=True)
        get_pca(sample_df, groups, motifs = True, transform = "CLR")
        mock_savefig.assert_not_called()

def test_get_pca_motifs_transform():
    df = sample_comp_glycomics_data()
    groups = [1]*6 + [2]*6
    with patch('viscose.Figure.save') as mock_savefig:
        get_pca(df, groups, motifs=True, transform="ALR")
        mock_savefig.assert_not_called()


def test_get_pca_with_custom_components(sample_df):
    """Test get_pca with custom principal components"""
    groups = [1, 1, 1]
    with patch('viscose.Figure.save') as mock_savefig:
        get_pca(sample_df, groups, pc_x=2, pc_y=3)
        mock_savefig.assert_not_called()

def test_get_pca_with_subplots():
    df = sample_comp_glycomics_data()
    groups = [1]*6 + [2]*6
    with patch('viscose.Figure.save') as mock_savefig:
        get_pca(df, groups, pc_x = 1, pc_y=2, eigenvalues=True)
        mock_savefig.assert_not_called()

@pytest.fixture
def sample_jtk_df():
    """
    Creates a test dataset for JTK analysis with:
    - 24h coverage with 4h intervals (0,4,8,12,16,20)
    - 2 replicates per timepoint
    - 4 glycans with different rhythmic patterns:
      - Man3GlcNAc2: Strong 24h rhythm
      - Man5GlcNAc2: Weak 12h rhythm
      - Man9GlcNAc2: Extremely weak 12h rhythm
      - Biantennary: No rhythm (control)
    """
    # Generate timepoints every 4 hours for 24 hours
    timepoints = [0, 3, 6, 9, 12, 15, 18, 21]
    columns = ['glycan'] + [f'T_h{t}_r{r}' for t in timepoints for r in [1, 2, 3]]
    # Create rhythmic patterns
    # Man3GlcNAc2: 24h cycle (peak at 12h)
    h24_pattern = [10, 15, 25, 27, 33, 25, 15, 10]  # Base values for 24h rhythm
    # Man5GlcNAc2: 12h cycle (peaks at 0h and 12h)
    h12_pattern = [25, 15, 17, 20, 25, 18, 13, 19]  # Base values for 12h rhythm
    # Man9GlcNAc2: Weak rhythm (tiny 12h amplitude)
    weak_rhythm = [20, 21, 19, 21, 22, 20, 21, 20]    # Stable values with small variation
    # Biantennary: No rhythm (random variation around mean)
    no_rhythm = [20, 20, 20, 20, 20, 20, 20, 20]    # Stable values with small variation
    # Add some noise to replicates (±10% variation)
    data = {
        'glycan': ['Man(a1-3)[Man(a1-6)]Man(b1-4)GlcNAc(b1-4)GlcNAc',
                   'Man(a1-2)Man(a1-3)[Man(a1-6)Man(a1-6)]Man(b1-4)GlcNAc(b1-4)GlcNAc',
                   'Man(a1-2)Man(a1-2)Man(a1-3)[Man(a1-2)Man(a1-3)[Man(a1-2)Man(a1-6)]Man(a1-6)]Man(b1-4)GlcNAc(b1-4)GlcNAc',
                   'Neu5Ac(a2-3)Gal(b1-4)GlcNAc(b1-2)Man(a1-3)[Neu5Ac(a2-3)Gal(b1-4)GlcNAc(b1-2)Man(a1-6)]Man(b1-4)GlcNAc(b1-4)[Fuc(a1-6)]GlcNAc']
    }
    # Add two replicates for each timepoint with small random variation
    np.random.seed(42)  # For reproducibility
    for t_idx, t in enumerate(timepoints):
        for r in [1, 2, 3]:
            col = f'T_h{t}_r{r}'
            base_values = [h24_pattern[t_idx], h12_pattern[t_idx], weak_rhythm[t_idx], no_rhythm[t_idx]]
            # Add 5% random noise
            noise = np.random.normal(0, 0.05, 4) * np.array(base_values)
            data[col] = np.array(base_values) + noise
    return pd.DataFrame(data)


def test_get_jtk_basic(sample_jtk_df):
    """Test basic functionality of get_jtk"""
    periods = [12, 24]
    result = get_jtk(sample_jtk_df, timepoints=8, interval=3, periods=periods)
    assert isinstance(result, pd.DataFrame)
    assert 'Adjusted_P_value' in result.columns
    assert 'Period_Length' in result.columns
    result = get_jtk(sample_jtk_df, timepoints=8, interval=3, periods=periods, transform="ALR")
    result = get_jtk(sample_jtk_df, timepoints=8, interval=3, periods=periods, transform="Nothing")
    assert result.significant.any()
    # The best of all phases and periods is corrected for their number, so noise is called no more often than any other test calls it
    noise = pd.DataFrame(np.random.default_rng(0).normal(10, 1, (400, 24)), columns = [f's{i}' for i in range(24)])
    test = JTKTest(8, periods, 3, 3)
    assert np.mean([test.test(x)[0] < 0.05 for x in noise.to_numpy()]) < 0.07
    try:
        result = get_jtk(sample_jtk_df, timepoints=8, interval=3, periods=periods, transform="wrong")
        return False
    except:
        pass
    # Odd max_stat: timepoints=3, replicates=1 → max_stat = 3*(3-1)/2 = 3 (odd)
    odd_df = pd.DataFrame({'glycan': ['Gal(b1-4)GlcNAc', 'Man(a1-3)GlcNAc'],
                           't1': [1.0, 2.0], 't2': [2.0, 1.0], 't3': [1.5, 1.5]})
    result = get_jtk(odd_df, timepoints = 3, interval = 1, periods = [2])
    assert isinstance(result, pd.DataFrame)
    with pytest.raises(ValueError, match = "cannot be split"):  # 16 samples do not divide into 5 timepoints
        get_jtk(sample_jtk_df, timepoints = 5, interval = 3, periods = periods)
    # A single period may be passed bare, as get_cosinor takes it; it was iterated as an int
    pd.testing.assert_frame_equal(get_jtk(sample_jtk_df, timepoints = 8, interval = 3, periods = 24, random_state = 0),
                                  get_jtk(sample_jtk_df, timepoints = 8, interval = 3, periods = [24], random_state = 0))


def test_get_jtk_with_motifs(sample_jtk_df):
    """Test get_jtk with motif analysis"""
    periods = [12, 24]
    result = get_jtk(sample_jtk_df, timepoints=8, interval=3, periods=periods, motifs=True)
    assert isinstance(result, pd.DataFrame)
    assert 'Adjusted_P_value' in result.columns
    # grouped_BH corrects within the motif families of the containment DAG
    grouped = get_jtk(sample_jtk_df, timepoints = 8, interval = 3, periods = periods, motifs = True, grouped_BH = True)
    assert set(grouped['Molecule_Name']) == set(result['Molecule_Name']) and grouped['Adjusted_P_value'].between(0, 1).all()


def test_get_jtk_with_transform(sample_jtk_df):
    """Test get_jtk with data transformation"""
    periods = [12, 24]
    result = get_jtk(sample_jtk_df, timepoints=8, interval=3, periods=periods, transform='CLR')
    assert isinstance(result, pd.DataFrame)


@pytest.fixture(scope = 'module')
def glycoform_timecourse():
    df = glycoproteomics_data_loader.human_milk_N_PMID34087070.iloc[:60, :].copy()
    df.columns = ['ID'] + [f'T1_h{t}_r{r}' for t in [1, 2, 3] for r in [1, 2]]
    return df


def test_time_series_and_jtk_accept_glycoforms(glycoform_timecourse, capsys):
    ts = get_time_series(glycoform_timecourse, glycoproteomics = True, grouped_BH = True)  # the IUPAC orientation heuristic must not transpose glycoform IDs
    assert 'corr p-val' in ts.columns and len(ts) > 0
    assert 'by_motif_family' in capsys.readouterr().out  # the composition DAG, not the Sia/Fuc fallback, drove the grouping
    jtk = get_jtk(glycoform_timecourse, timepoints = 3, interval = 4, periods = [2], glycoproteomics = True)
    assert 'Adjusted_P_value' in jtk.columns and len(jtk) > 0
    # every site missed in one sample, the first one seen at a single timepoint only
    rng = np.random.default_rng(0)
    holes = pd.DataFrame(2 ** rng.normal(8, 0.3, (9, 12)), columns = [f'T1_h{t}_r{r}' for t in (0, 4, 8, 12) for r in range(3)])
    holes.insert(0, 'ID', [f'P{s}_10_{c}' for s in range(3) for c in ('H5N4', 'H5N4F1', 'H5N4F1A1')])
    holes.iloc[:3, 4:], holes.iloc[3:6, 1], holes.iloc[6:, 5] = 0.0, 0.0, 0.0
    curved = get_time_series(holes, degree = 2, min_samples = 0).set_index('Glycan')
    assert (curved.loc[[g for g in curved.index if g.startswith('P0')], 'p-val'] == 1).all() and (curved['p-val'] < 1).any()
    with pytest.raises(ValueError, match = 'get_cosinor'):
        get_jtk(holes, timepoints = 4, interval = 4, periods = [12])


def test_get_cosinor(sample_jtk_df, tmp_path):
    man3 = 'Man(a1-3)[Man(a1-6)]Man(b1-4)GlcNAc(b1-4)GlcNAc'
    res = get_cosinor(sample_jtk_df, timepoints = 8, interval = 3, periods = [12, 24], random_state = 0)
    assert {'Molecule_Name', 'P_value', 'Period_Length', 'Mesor', 'Amplitude', 'Acrophase', 'R2', 'Adjusted_P_value',
            'significant'} <= set(res.columns)
    assert res.attrs['test'] == 'cosinor' and len(res) == len(sample_jtk_df) and (
                res['Adjusted_P_value'] >= res['P_value']).all()
    row = res[res['Molecule_Name'] == man3].iloc[0]
    assert row['significant'] and row['Period_Length'] == 24 and 9 < row[
        'Acrophase'] < 15  # the 24 h glycan peaks at 12 h
    pd.testing.assert_frame_equal(res, get_cosinor(sample_jtk_df, timepoints = np.repeat(np.arange(8) * 3.0, 3),
                                                   periods = [12, 24],
                                                   random_state = 0))  # explicit times match the shorthand
    keep = [c for c in sample_jtk_df.columns if
            c not in ('T_h9_r1', 'T_h9_r2', 'T_h9_r3', 'T_h15_r2')]  # uneven spacing and replication
    uneven = get_cosinor(sample_jtk_df[keep], timepoints = [float(c.split('_h')[1].split('_')[0]) for c in keep[1:]],
                         periods = 24, random_state = 0)
    assert uneven.loc[uneven['Molecule_Name'] == man3, 'significant'].iloc[0]
    single = get_cosinor(sample_jtk_df, timepoints = 8, interval = 3, periods = 24, random_state = 0).set_index(
        'Molecule_Name')
    best24 = res[res['Period_Length'] == 24].set_index('Molecule_Name')['P_value']
    assert (single['Period_Length'] == 24).all() and np.allclose(np.minimum(single.loc[best24.index, 'P_value'] * 2, 1),
                                                                 best24)  # two candidate periods double the p-value, one leaves it as is
    sample_jtk_df.to_csv(tmp_path / 'jtk.csv', index = False)
    assert len(get_cosinor(tmp_path / 'jtk.csv', timepoints = 8, interval = 3)) == len(sample_jtk_df)
    for transform in ('ALR', 'Nothing'):
        assert not get_cosinor(sample_jtk_df, timepoints = 8, interval = 3, transform = transform).empty
    with pytest.raises(ValueError, match = "Only ALR and CLR"):
        get_cosinor(sample_jtk_df, timepoints = 8, interval = 3, transform = 'wrong')
    with pytest.raises(ValueError, match = "cannot be split"):
        get_cosinor(sample_jtk_df, timepoints = 5)
    # samples every 6 h see only one of the two waves of a 12 h rhythm, so it peaks at one of them
    sparse = get_cosinor(sample_jtk_df[[c for c in sample_jtk_df.columns if '_h' not in c or c.endswith('_r1')]], timepoints = 8, interval = 6, periods = 12, random_state = 0)
    assert len(sparse) == len(sample_jtk_df) and (sparse['Amplitude'] > 0).all() and np.allclose(sparse['Acrophase'] % 6, 0)
    with pytest.raises(ValueError, match = "one time per sample column"):
        get_cosinor(sample_jtk_df, timepoints = [0, 3, 6])
    with pytest.raises(ValueError, match = "at least 4 distinct"):
        get_cosinor(sample_jtk_df, timepoints = 3)
    with pytest.raises(ValueError, match = "positive"):
        get_cosinor(sample_jtk_df, timepoints = 8, periods = [0])


def test_get_cosinor_motifs(sample_jtk_df):
    res = get_cosinor(sample_jtk_df, timepoints = 8, interval = 3, motifs = True, random_state = 0)
    assert not res.empty and res['Molecule_Name'].is_unique and res.attrs['test'] == 'cosinor'
    custom = get_cosinor(sample_jtk_df, timepoints = 8, interval = 3, motifs = True, feature_set = 'custom',
                         custom_motifs = ['Man(a1-2)Man', 'Neu5Ac(a2-3)Gal'], grouped_BH = False, random_state = 0)
    assert set(custom['Molecule_Name']) == {'Man(a1-2)Man', 'Neu5Ac(a2-3)Gal'}
    for transform in ('ALR', 'Nothing'):
        assert not get_cosinor(sample_jtk_df, timepoints = 8, interval = 3, motifs = True, transform = transform).empty
    with pytest.raises(ValueError, match = "Only ALR and CLR"):
        get_cosinor(sample_jtk_df, timepoints = 8, interval = 3, motifs = True, transform = 'wrong')


def test_get_cosinor_glycoforms(glycoform_timecourse, capsys):
    res = get_cosinor(glycoform_timecourse, timepoints = [0, 4, 8, 12, 16, 20],
                      glycoproteomics = True, grouped_BH = True)  # unreplicated timepoints
    assert 'by_motif_family' in capsys.readouterr().out  # the composition DAG drove the grouping
    assert len(res) > 0 and res['P_value'].between(0, 1).all()


def test_get_cosinor_calibration_and_formula():
    rng, t = np.random.default_rng(1), np.repeat(np.arange(0, 48, 4.0), 3)
    names = [f'Hex{h}HexNAc{n}' for h in range(3, 11) for n in range(2, 7)]
    share, batch = [], []
    for _ in range(20):  # every sample counts, so noise has p < 0.05 in 5% of features, also when whole timepoints share a batch effect
        noise = rng.normal(0, 0.3, (40, 36))
        for out, y in ((share, noise), (batch, noise + np.repeat(rng.normal(0, 0.4, (40, 12)), 3, axis = 1))):
            df = pd.DataFrame(2.0 ** (5 + y), columns = [f's{i}' for i in range(36)])
            df.insert(0, 'glycan', names)
            res = get_cosinor(df, timepoints = t, random_state = 0)
            out.append((res['P_value'] < 0.05).mean())
    assert 0.02 < np.mean(share) < 0.08 and np.mean(batch) < 0.1
    assert res.attrs['timepoint_correlation'][24] > 0.3
    # A rhythm in one of two groups: '~ rhythm * diet' finds it, with the amplitude of each group, and leaves the shared rhythm alone
    y, zt = rng.normal(0, 0.2, (40, 48)), np.tile(np.repeat(np.arange(0, 24, 4.0), 4), 2)
    y[0, 24:] += 1.5 * np.cos(2 * np.pi * (zt[24:] - 8) / 24)
    y[1] += 1.5 * np.cos(2 * np.pi * (zt - 8) / 24)
    df = pd.DataFrame(2.0 ** (5 + y), columns = [f's{i}' for i in range(48)])
    df.insert(0, 'glycan', names)
    meta = pd.DataFrame({'diet': ['chow'] * 24 + ['fat'] * 24, 'zt': zt}, index = df.columns[1:])
    res = get_cosinor(df, timepoints = 'zt', metadata = meta, formula = '~ rhythm * diet', random_state = 0).set_index('Molecule_Name')
    assert res['significant'][names[0]] and not res['significant'][names[1]] and res.attrs['test'] == 'cosinor test of rhythm:diet'
    assert res['Amplitude_fat'][names[0]] > 1.2 > 0.4 > res['Amplitude_chow'][names[0]] and abs(res['Acrophase_fat'][names[0]] - 8) < 1
    assert get_cosinor(df, timepoints = 'zt', metadata = meta, formula = '~ rhythm * diet', test = 'C(diet) : rhythm', random_state = 0).set_index('Molecule_Name').equals(res)
    both = get_cosinor(df, timepoints = 'zt', metadata = meta, formula = '~ rhythm + diet', random_state = 0).set_index('Molecule_Name')
    assert both['significant'][names[1]] and 'Amplitude' in both.columns
    with pytest.raises(ValueError, match = 'Name the rhythm'):
        get_cosinor(df, timepoints = 'zt', metadata = meta, formula = '~ diet')
    with pytest.raises(ValueError, match = 'no column'):
        get_cosinor(df, timepoints = 'hour', metadata = meta)
    with pytest.raises(ValueError, match = 'needs metadata'):
        get_cosinor(df, timepoints = zt, formula = '~ rhythm * diet')
    with pytest.raises(ValueError, match = 'fall on one phase'):
        get_cosinor(df, timepoints = zt, periods = [4])


def test_get_jtk_reads_paths(sample_jtk_df, tmp_path):
    sample_jtk_df.to_csv(tmp_path / 'jtk.csv', index = False)
    assert len(get_jtk(tmp_path / 'jtk.csv', timepoints = 8, interval = 3, periods = [24])) == len(sample_jtk_df)


def test_multi_feature_scoring_basic(sample_df):
    """Test basic functionality of multi_feature_scoring"""
    np.random.seed(42)
    n_features = 5
    n_samples = 10
    data = np.random.rand(n_features, n_samples)
    # Make the first feature strongly predictive
    data[0, :5] = 0.1  # Clear signal for group 1
    data[0, 5:] = 0.9  # Clear signal for group 2
    # Make the second feature moderately predictive
    data[1, :5] = 0.3
    data[1, 5:] = 0.7
    df_transformed = pd.DataFrame(data)
    group1 = [0, 1, 2, 3, 4]
    group2 = [5, 6, 7, 8, 9]
    model, roc_auc, selected_features = multi_feature_scoring(df_transformed, group1, group2)
    assert hasattr(model, 'predict')
    assert 0 <= roc_auc <= 1
    assert roc_auc > 0.5
    # Small values zero every L1 coefficient at the default penalty, which left no feature to fit
    _, roc_small, selected_small = multi_feature_scoring(df_transformed * 0.05, group1, group2)
    assert selected_small and roc_small > 0.5


def test_multi_feature_scoring_with_filepath(sample_df):
    """Test multi_feature_scoring with file saving"""
    np.random.seed(42)
    n_features = 5
    n_samples = 10
    data = np.random.rand(n_features, n_samples)
    # Make the first feature strongly predictive
    data[0, :5] = 0.1
    data[0, 5:] = 0.9
    df_transformed = pd.DataFrame(data)
    group1 = [0, 1, 2, 3, 4]
    group2 = [5, 6, 7, 8, 9]
    with patch('viscose.Figure.save') as mock_savefig:
        multi_feature_scoring(df_transformed, group1, group2, filepath = 'test.png')
        mock_savefig.assert_called_once()


def test_multi_feature_scoring_imbalanced_groups(sample_df):
    """Test multi_feature_scoring with imbalanced groups"""
    np.random.seed(42)
    n_features = 5
    n_samples = 10
    data = np.random.rand(n_features, n_samples)
    # Make the first feature strongly predictive
    data[0, :4] = 0.1  # Group 1 (4 samples)
    data[0, 4:] = 0.9  # Group 2 (6 samples)
    df_transformed = pd.DataFrame(data)
    group1 = [0, 1, 2, 3]
    group2 = [4, 5, 6, 7, 8, 9]
    model, roc_auc, selected_features = multi_feature_scoring(df_transformed, group1, group2)
    assert hasattr(model, 'predict')
    assert 0 <= roc_auc <= 1
    assert roc_auc > 0.5
    # a group of one sample leaves nothing to hold out: the model is still fit, with no ROC AUC
    with pytest.warns(UserWarning, match = 'nothing to hold out'):
        model, roc_auc, selected_features = multi_feature_scoring(df_transformed, list(range(9)), [9])
    assert np.isnan(roc_auc) and hasattr(model, 'predict') and selected_features


def test_multi_feature_scoring_no_group2(sample_df):
    """Test basic functionality of multi_feature_scoring"""
    np.random.seed(42)
    n_features = 5
    n_samples = 10
    data = np.random.rand(n_features, n_samples)
    # Make the first feature strongly predictive
    data[0, :5] = 0.1  # Clear signal for group 1
    data[0, 5:] = 0.9  # Clear signal for group 2
    # Make the second feature moderately predictive
    data[1, :5] = 0.3
    data[1, 5:] = 0.7
    df_transformed = pd.DataFrame(data)
    group1 = [0, 0, 0, 0, 0, 1, 1, 1, 1, 1]
    model, roc_auc, selected_features = multi_feature_scoring(df_transformed, group1, None)
    assert hasattr(model, 'predict')
    assert 0 <= roc_auc <= 1
    assert roc_auc > 0.5
    assert 0 in selected_features


def test_get_glycoshift_per_site_glycan_class():
    # the shipped O-glycoproteomics dataset carries its class, so no site gets N-glycan type terms (106 of its 258 glycoforms were high_Man before)
    df = glycoproteomics_data_loader.schistosoma_mansoni_sex_O_PMID41545360
    out = get_glycoshift_per_site(df, random_state = 42)
    assert not [c for c in out.columns if c.startswith(('high_Man', 'hybrid', 'complex', 'antennary_Fuc'))]
    assert 'complex_Condition_corr_pval' in get_glycoshift_per_site(df, glycan_class = 'N', random_state = 42).columns
    # a formula fits each site by its design and by the design's interaction with every glycan feature, so '~ group' is the two-group call
    lv = df.metadata['group'].astype(str)
    by_formula = get_glycoshift_per_site(df, formula = '~ group', contrast = ('group', lv[list(df.group2)[0]], lv[list(df.group1)[0]]), random_state = 42)
    pd.testing.assert_frame_equal(by_formula, out)
    assert by_formula.attrs['test'].startswith('moderated t-test of group')
    pd.testing.assert_frame_equal(get_glycoshift_per_site(df.set_index(df.columns[0]), formula = '~ group', metadata = df.metadata, contrast = ('group', lv[list(df.group2)[0]], lv[list(df.group1)[0]]), random_state = 42), out)
    with pytest.raises(ValueError, match = 'replaces group1'):
        get_glycoshift_per_site(df, group1 = list(df.group1), group2 = list(df.group2), formula = '~ group')


def test_get_glycoshift_per_site_moderated():
    # each sample's profile at a site is the regression of its glycoforms on their features, and the profiles are compared between the samples with one variance prior over all sites and features
    rng, comps, acids = np.random.default_rng(0), ['H5N4', 'H6N5', 'H5N4A1', 'H5N4A2', 'H6N5A2', 'H6N5A3'], np.array([0, 0, 1, 2, 2, 3])
    g1, g2 = [f'a{i}' for i in range(4)], [f'b{i}' for i in range(4)]
    logs = rng.normal(0, rng.uniform(0.05, 0.4, (8, 1, 1)), (8, 6, 8))
    logs[:4, :, 4:] += 0.8 * acids[:, None]  # sialylation rises at four of eight sites
    df = pd.DataFrame(2 ** (10 + logs.reshape(48, 8)), columns = g1 + g2, index = [f'P{s}_10_{c}' for s in range(8) for c in comps]).rename_axis('ID').reset_index()
    out = get_glycoshift_per_site(df, group1 = g1, group2 = g2, impute = False, random_state = 0).sort_index()
    clr = preprocess_data(df, group1 = g1, group2 = g2, experiment = 'diff', glycoproteomics = True, impute = False, random_state = 0, motif_dag = False)[0].loc[df['ID'], g1 + g2].to_numpy().reshape(8, 6, 8)
    feats = process_for_glycoshift(df.set_index('ID').iloc[:6])
    weights = np.linalg.pinv(np.column_stack([np.ones(6), feats[0][[c for c in feats[1] if feats[0][c].max() > 0]].to_numpy(dtype = float)]))
    norm, terms = np.linalg.norm(weights, axis = 1), ['Condition'] + [f'{c}_Condition' for c in feats[1] if feats[0][c].max() > 0]
    Y = (weights @ clr / norm[:, None]).reshape(-1, 8)
    est, s2 = Y[:, 4:].mean(axis = 1) - Y[:, :4].mean(axis = 1), (Y[:, :4].var(axis = 1, ddof = 1) + Y[:, 4:].var(axis = 1, ddof = 1)) / 2
    p = _moderated_test(s2, 6, est = est, var = 0.5, scale_var = 0.07 ** 2)[0].reshape(8, -1)
    for k, term in enumerate(terms):
        assert np.allclose(out[f'{term}_coefficient'], est.reshape(8, -1)[:, k] * norm[k]) and np.allclose(out[f'{term}_corr_pval'], correct_multiple_testing(p[:, k], out.attrs['alpha'])[0])
    sia = next(t for t in terms if t.startswith(('Neu5Ac', 'A_')))
    assert out[f'{sia}_significant'].iloc[:4].all()


def test_get_glycoshift_per_site_basic(sample_glycoshift_df):
    """Test basic functionality of get_glycoshift_per_site"""
    group1 = ['sample1', 'sample2']
    group2 = ['sample3', 'sample4']
    result = get_glycoshift_per_site(sample_glycoshift_df, group1, group2)
    assert isinstance(result, pd.DataFrame)
    assert 'Condition_corr_pval' in result.columns


def test_get_glycoshift_per_site_with_custom_params(sample_glycoshift_df):
    """Test get_glycoshift_per_site with custom parameters"""
    group1 = ['sample1', 'sample2']
    group2 = ['sample3', 'sample4']
    result = get_glycoshift_per_site(sample_glycoshift_df, group1, group2,
                                    min_samples=0.3, gamma=0.2)
    assert isinstance(result, pd.DataFrame)


def test_get_glycoshift_per_site_paired(sample_glycoshift_df):
    """Test get_glycoshift_per_site with paired samples"""
    group1 = ['sample1', 'sample2']
    group2 = ['sample3', 'sample4']
    result = get_glycoshift_per_site(sample_glycoshift_df, group1, group2,
                                    paired=True)
    assert isinstance(result, pd.DataFrame)
    # every pair has a random intercept, which finds a shift that differences between subjects hide
    rng, comps, acids = np.random.default_rng(2), ['H5N4', 'H6N5', 'H5N4A1', 'H5N4A2', 'H6N5A2', 'H6N5A3'], np.array([0, 0, 1, 2, 2, 3])
    g1, g2 = [f'a{i}' for i in range(4)], [f'b{i}' for i in range(4)]
    logs = rng.normal(0, 0.1, (12, 6, 8)) + np.tile(rng.normal(0, 0.6, (12, 1, 4)), 2) * acids[:, None]
    logs[:4, :, 4:] += 0.8 * acids[:, None]
    df = pd.DataFrame(2 ** (10 + logs.reshape(72, 8)), columns = g1 + g2, index = [f'P{s:02d}_10_{c}' for s in range(12) for c in comps]).rename_axis('ID').reset_index()
    pairs, plain = [get_glycoshift_per_site(df, group1 = g1, group2 = g2, paired = p, impute = False, random_state = 0).sort_index() for p in (True, False)]
    meta = pd.DataFrame({'group': ['a'] * 4 + ['b'] * 4, 'subject': [f's{i}' for i in range(4)] * 2}, index = g1 + g2)
    by_formula = get_glycoshift_per_site(df, formula = '~ group + (1 | subject)', contrast = ('group', 'b', 'a'), metadata = meta, impute = False, random_state = 0).sort_index()
    pd.testing.assert_frame_equal(pairs, by_formula, check_like = True)
    sia = next(c for c in pairs.columns if c.startswith('Neu5Ac') and c.endswith('_significant'))
    assert pairs[sia].iloc[:4].all() and plain[sia].sum() == 1 and pairs.attrs['test'] == 'moderated paired t-test of group: 2 vs 1'


def test_get_glycoshift_per_site_no_imputation(sample_glycoshift_df):
    """Test get_glycoshift_per_site without imputation"""
    group1 = ['sample1', 'sample2']
    group2 = ['sample3', 'sample4']
    result = get_glycoshift_per_site(sample_glycoshift_df, group1, group2,
                                    impute=False)
    assert isinstance(result, pd.DataFrame)


def test_get_glycoshift_per_site_measured_only():
    # C1-INH digests (2026-11-11): sites quantified in one sample of eight were called at q 1e-17, as glycoforms a sample never identified were imputed
    rng = np.random.default_rng(0)
    g1, g2 = [f'ctrl_{i}' for i in range(4)], [f'sia_{i}' for i in range(4)]
    comps = ['H5N4', 'H5N4A1', 'H5N4A2', 'H5N4F1', 'H5N4F1A2']
    dense = pd.DataFrame(rng.lognormal(10, 0.3, (5, 8)), columns = g1 + g2, index = [f'P1_10_{c}' for c in comps])
    sparse = pd.DataFrame(np.nan, columns = g1 + g2, index = ['P2_20_H1N2', 'P2_20_H1N2A1', 'P3_30_H2N2F2', 'P3_30_H3N3'])
    sparse.loc['P2_20_H1N2', 'ctrl_0'], sparse.loc['P2_20_H1N2A1', 'ctrl_0'] = 5e6, 5e8
    sparse.loc['P3_30_H2N2F2', 'sia_3'], sparse.loc['P3_30_H3N3', 'sia_1'] = 1e7, 1e7
    out = get_glycoshift_per_site(pd.concat([dense, sparse]).rename_axis('glycoform_id').reset_index(), group1 = g1, group2 = g2, random_state = 0)
    assert out.index.tolist() == ['P1_10']  # sites without two measured samples per group have no variance to test against
    assert not out.filter(like = '_significant').any(axis = None)  # one noisy site with no change
    # a site whose glycoforms each appear in one group only shares no measured log-ratio between the groups, only floors
    split = pd.DataFrame({'P4_40_H5N4': [np.nan] * 4 + [2e7] * 4, 'P4_40_H5N4A2': [8e6] * 4 + [np.nan] * 4}, index = g1 + g2).T
    with pytest.raises(ValueError, match = 'detection'):
        get_glycoshift_per_site(split.rename_axis('glycoform_id').reset_index(), group1 = g1, group2 = g2)


@pytest.fixture
def simple_network():
    # Create a simple directed network
    G = nx.DiGraph()
    G.add_edge("Gal(b1-4)Glc-ol", "GlcNAc(b1-3)Gal(b1-4)Glc-ol", diffs="GlcNAc(b1-3)")
    G.add_edge("GlcNAc(b1-3)Gal(b1-4)GlcNAc-ol", "Gal(b1-4)GlcNAc(b1-3)Gal(b1-4)Glc-ol", diffs="Gal(b1-4)")
    nx.set_node_attributes(G, {
        "Gal(b1-4)Glc-ol": {"virtual": 0},
        "Gal(b1-4)GlcNAc-ol": {"virtual": 0},
        "Gal(b1-4)GlcNAc(b1-3)Gal(b1-4)Glc-ol": {"virtual": 0}
    })
    return G


def test_safe_compare():
    g1 = glycan_to_nxGraph("Gal(b1-4)Glc-ol")
    g2 = glycan_to_nxGraph("Gal(b1-4)Glc-ol")
    g3 = glycan_to_nxGraph("Gal(b1-4)GlcNAc-ol")
    assert safe_compare(g1, g2) == True
    assert safe_compare(g1, g3) == False
    assert safe_compare(g1, None) == False


def test_safe_index():
    glycan = "Gal(b1-4)Glc-ol"
    graph_dic = {}
    result = safe_index(glycan, graph_dic)
    assert isinstance(result, GlycanGraph)
    assert glycan in graph_dic
    assert graph_dic[glycan] == result
    # a networkx graph a caller put into the dictionary is read as the same glycan
    assert safe_index(glycan, {glycan: glycan_to_nxGraph(glycan)}).nodes == result.nodes


def test_create_neighbors():
    glycan = "Gal(b1-4)GlcNAc(b1-3)Gal(b1-4)Glc-ol"
    ggraph = glycan_to_nxGraph(glycan)
    neighbors = create_neighbors(ggraph)
    assert len(neighbors) > 0
    assert all(isinstance(n, GlycanGraph) for n in neighbors)
    assert len(neighbors[0]) < len(ggraph)
    assert [graph_to_string(n) for n in neighbors] == [graph_to_string(n) for n in create_neighbors(_glycan_graph(glycan))]
    neighbors = create_neighbors(glycan_to_nxGraph("Glc-ol"))
    assert neighbors == ()
    # A floating bit is deferred until the backbone is minimal, so only backbone pairs are cleaved first
    assert create_neighbors(glycan_to_nxGraph("{Fuc(a1-?)}Gal(b1-4)GlcNAc(b1-3)Gal"))


def test_apply_constraints_without_matching_rules():
    net = nx.DiGraph()
    net.add_edge('Gal(b1-4)Gal', 'Gal(b1-4)Gal(b1-4)Gal', diffs='Gal(b1-4)')
    nx.set_node_attributes(net, 0, 'virtual')
    assert apply_constraints(net, constraints=[]) is net


def test_find_diff():
    graph_dic = {}
    glycan_a = "Gal(b1-4)GlcNAc(b1-3)Gal(b1-4)Glc-ol"
    glycan_b = "Gal(b1-4)Glc-ol"
    diff = find_diff(glycan_a, glycan_b)
    assert isinstance(diff, str)
    assert "GlcNAc" in diff
    assert find_diff(glycan_a, glycan_a) == ""
    assert find_diff(glycan_a, "Gal(b1-3)[GlcNAc(b1-6)]GalNAc") == "disregard"
    a = "{Fuc(a1-2/3/6)}Gal(b1-4)GlcNAc(b1-2)Man(a1-3/6)[Gal(b1-4)GlcNAc(b1-2/4/6)[Gal(b1-4)GlcNAc(b1-2/4/6)]Man(a1-3/6)]Man(b1-4)GlcNAc(b1-4)GlcNAc"
    b = "{Fuc(a1-2/3/6)}{Neu5Ac(a2-3/6/8)}Gal(b1-4)GlcNAc(b1-2)Man(a1-3/6)[GlcNAc(b1-2/4/6)[GlcNAc(b1-2/4/6)]Man(a1-3/6)]Man(b1-4)GlcNAc(b1-4)GlcNAc"
    assert find_diff(a, b) == "disregard"


def test_construct_network(simple_glycans):
    network = construct_network(simple_glycans)
    assert isinstance(network, nx.DiGraph)
    assert len(network.nodes()) >= len(simple_glycans)
    assert len(network.edges()) > 0
    assert all("diffs" in data for _, _, data in network.edges(data=True))
    network = construct_network(simple_glycans, edge_type="enzyme")
    network = construct_network(simple_glycans, edge_type="monosaccharide")
    # established biochemistry constrains the order, not the structure: FUT8 after MGAT3 is forbidden, MGAT3 after FUT8 is not
    bisected = ['GlcNAc(b1-2)Man(a1-3)[Man(a1-6)]Man(b1-4)GlcNAc(b1-4)GlcNAc',
                'GlcNAc(b1-2)Man(a1-3)[GlcNAc(b1-2)Man(a1-6)][GlcNAc(b1-4)]Man(b1-4)GlcNAc(b1-4)GlcNAc',
                'GlcNAc(b1-2)Man(a1-3)[GlcNAc(b1-2)Man(a1-6)][GlcNAc(b1-4)]Man(b1-4)GlcNAc(b1-4)[Fuc(a1-6)]GlcNAc']
    plain, constrained = construct_network(bisected, constraints = False), construct_network(bisected)
    assert len(constrained.edges()) < len(plain.edges())
    assert all(canonicalize_iupac(g) in constrained for g in bisected)  # no observed structure is lost
    fucosylated = canonicalize_iupac(bisected[-1])
    assert constrained.in_degree(fucosylated) > 0 and all(subgraph_isomorphism(u, 'GlcNAc(b1-4)Man(b1-4)GlcNAc') is False for u in constrained.predecessors(fucosylated) if 'Fuc' not in u)
    flagged = nx.get_edge_attributes(apply_constraints(plain.copy(), prune = False), 'constraint')
    n_enzymes = {r['enzyme'] for r in _load_constraints()
                 if not isinstance(r['glycan_class'], str) or 'N' in str(r['glycan_class']).split('/')}
    assert flagged and {c.split(':')[0] for c in flagged.values()} <= n_enzymes
    assert {'FUT8', 'MGAT3'} <= {c.split(':')[0] for c in
                                 flagged.values()}  # the bisecting-core order rules this fixture exists to exercise
    sialyl_tn = construct_network(['GalNAc', 'Neu5Ac(a2-6)GalNAc', 'Gal(b1-3)[Neu5Ac(a2-6)]GalNAc'])
    assert not sialyl_tn.has_edge('Neu5Ac(a2-6)GalNAc', 'Gal(b1-3)[Neu5Ac(a2-6)]GalNAc')  # core 1 is not built on sialyl-Tn
    assert sialyl_tn.has_edge('Gal(b1-3)GalNAc', 'Gal(b1-3)[Neu5Ac(a2-6)]GalNAc')  # the physiological order survives
    orphan = nx.DiGraph([('Neu5Ac(a2-6)GalNAc', 'Gal(b1-3)[Neu5Ac(a2-6)]GalNAc')])
    nx.set_edge_attributes(orphan, {('Neu5Ac(a2-6)GalNAc', 'Gal(b1-3)[Neu5Ac(a2-6)]GalNAc'): 'Gal(b1-3)'}, 'diffs')
    nx.set_node_attributes(orphan, {n: 0 for n in orphan}, 'virtual')
    kept = apply_constraints(orphan)  # the only route to an observed structure is kept, but flagged
    assert len(kept.edges()) == 1 and 'C1GALT1' in list(nx.get_edge_attributes(kept, 'constraint').values())[0]
    assert set(construct_network('Gal(b1-4)Glc-ol')) == {'Gal(b1-4)Glc-ol'}  # a bare string is one glycan
    frame = pd.DataFrame({'glycan': simple_glycans, 's1': [10.0, 5.0, 3.0, 1.0], 's2': [8.0, 6.0, 0.0, 2.0]})
    from_frame = construct_network(frame)  # an abundance frame supplies the glycans and their mean share-normalized abundances
    abundance = nx.get_node_attributes(from_frame, 'abundance')
    assert set(simple_glycans) <= set(from_frame) and abundance['Gal(b1-4)Glc-ol'] > abundance['Gal(b1-4)GlcNAc(b1-3)Gal(b1-4)Glc-ol']
    # one structure listed twice counts with both of its abundances
    twice = construct_network(['Gal(b1-4)Glc-ol', 'Fuc(a1-2)Gal(b1-4)Glc-ol', 'Fuc(a1-2)Gal(b1-4)Glc-ol'], abundances = [10.0, 2.0, 3.0])
    assert nx.get_node_attributes(twice, 'abundance')['Fuc(a1-2)Gal(b1-4)Glc-ol'] == 5.0


def test_construct_network_unknown_class():
    with pytest.raises(ValueError):
        construct_network(['Xyl(b1-4)Xyl', 'Xyl'])
    # a single root passed as a bare string is one root, not a set of its characters
    milk = ['Neu5Ac(a2-3)Gal(b1-4)Glc-ol', 'Gal(b1-4)Glc-ol']
    assert set(construct_network(milk, permitted_roots = 'Gal(b1-4)Glc-ol')) == set(
        construct_network(milk, permitted_roots = frozenset({'Gal(b1-4)Glc-ol'})))
    unrooted = nx.DiGraph()
    unrooted.add_node('Xyl(b1-2)Xyl')
    with pytest.raises(ValueError, match = 'Could not detect the glycan class'):
        infer_network_root(unrooted)


def test_prune_network(simple_glycans):
    net = construct_network(simple_glycans)
    nx.set_node_attributes(net, {
        "Gal(b1-4)Glc-ol": {"abundance": 0.5},
        "Neu5Ac(a2-6)Gal(b1-4)Glc-ol": {"abundance": 0.0},
        "Neu5Ac(a2-3)Gal(b1-4)Glc-ol": {"abundance": 0.5},
        "Gal(b1-4)GlcNAc(b1-3)Gal(b1-4)Glc-ol": {"abundance": 0.8}
    })
    pruned = prune_network(net, threshold=0.1)
    assert isinstance(pruned, nx.DiGraph)
    assert len(pruned.nodes()) < len(net.nodes())
    assert "Neu5Ac(a2-6)Gal(b1-4)Glc-ol" not in pruned.nodes()


def test_extend_glycans():
    glycans = {"Gal(b1-4)Glc-ol"}
    reactions = {"Fuc(a1-3)", "GlcNAc(b1-3)"}
    new_glycans = extend_glycans(glycans, reactions)
    assert isinstance(new_glycans, set)
    assert len(new_glycans) > 0
    assert all(isinstance(g, str) for g in new_glycans)
    assert all(g.endswith('Glc-ol') for g in new_glycans)


def test_highlight_network_motif(simple_network):
    motif = "Gal(b1-4)Glc"
    highlighted = highlight_network(simple_network, highlight="motif", motif=motif)
    assert isinstance(highlighted, nx.DiGraph)
    assert all("origin" in data for _, data in highlighted.nodes(data=True))
    assert all(data["origin"] in ["a1", "b2"]
              for _, data in highlighted.nodes(data=True))
    highlighted = highlight_network(simple_network, highlight="motif", motif="Gal(b1-4)")
    highlighted = highlight_network(simple_network, highlight="motif", motif="r.-.")
    highlighted = highlight_network(simple_network, highlight="species", species='Lama_pacos')
    try:
        highlighted = highlight_network(simple_network, highlight="wrong")
        return False
    except ValueError:
        pass
    try:
        highlighted = highlight_network(simple_network, highlight="motif")
        return False
    except ValueError:
        pass
    try:
        highlighted = highlight_network(simple_network, highlight="species")
        return False
    except ValueError:
        pass
    try:
        highlighted = highlight_network(simple_network, highlight="abundance")
        return False
    except ValueError:
        pass
    try:
        highlighted = highlight_network(simple_network, highlight="conservation")
        return False
    except ValueError:
        pass


def test_highlight_network_abundance(simple_network):
    abundance_df = pd.DataFrame({
        "glycan": list(simple_network.nodes()),
        "rel_intensity": [0.5] * len(simple_network)
    })
    highlighted = highlight_network(simple_network, highlight="abundance",
                                  abundance_df=abundance_df)
    assert isinstance(highlighted, nx.DiGraph)
    assert all("abundance" in data for _, data in highlighted.nodes(data=True))
    assert all(isinstance(data["abundance"], (int, float))
              for _, data in highlighted.nodes(data=True))


@pytest.fixture
def sample_network():
    G = nx.DiGraph()
    # Create a diamond-like structure
    G.add_edge("Gal(b1-4)Glc-ol", "Neu5Ac(a2-3)Gal(b1-4)Glc-ol", diffs="Neu5Ac(a2-3)")
    G.add_edge("Gal(b1-4)Glc-ol", "Neu5Ac(a2-6)Gal(b1-4)Glc-ol", diffs="Neu5Ac(a2-6)")
    G.add_edge("Neu5Ac(a2-3)Gal(b1-4)Glc-ol", "Neu5Ac(a2-3)[Neu5Ac(a2-6)]Gal(b1-4)Glc-ol", diffs="Neu5Ac(a2-6)")
    G.add_edge("Neu5Ac(a2-6)Gal(b1-4)Glc-ol", "Neu5Ac(a2-3)[Neu5Ac(a2-6)]Gal(b1-4)Glc-ol", diffs="Neu5Ac(a2-3)")
    G.add_edge("Gal(b1-4)Glc-ol", "Fuc(a1-2)Gal(b1-4)Glc-ol", diffs="Fuc(a1-2)")
    G.add_edge("Fuc(a1-2)Gal(b1-4)Glc-ol", "Fuc(a1-2)Gal(b1-4)[Fuc(a1-3)]Glc-ol", diffs="Fuc(a1-3)")
    # Set node attributes
    nx.set_node_attributes(G, {
        "Gal(b1-4)Glc-ol": {"virtual": 0, "abundance": 10.0},
        "Neu5Ac(a2-3)Gal(b1-4)Glc-ol": {"virtual": 0, "abundance": 5.0},
        "Neu5Ac(a2-6)Gal(b1-4)Glc-ol": {"virtual": 1, "abundance": 3.0},
        "Neu5Ac(a2-3)[Neu5Ac(a2-6)]Gal(b1-4)Glc-ol": {"virtual": 0, "abundance": 7.0},
        "Fuc(a1-2)Gal(b1-4)Glc-ol": {"virtual": 0, "abundance": 1.0},
        "Fuc(a1-2)Gal(b1-4)[Fuc(a1-3)]Glc-ol": {"virtual": 0, "abundance": 0.5}
    })
    return G


@pytest.fixture
def abundance_data():
    return pd.DataFrame({
        'glycan': ["Gal(b1-4)Glc-ol", "Gal(b1-4)GlcNAc(b1-3)Gal(b1-4)Glc-ol",
                  "Fuc(a1-2)Gal(b1-4)GlcNAc(b1-3)Gal(b1-4)Glc-ol"],
        'sample1': [10.0, 5.0, 7.0],
        'sample2': [8.0, 6.0, 8.0],
        'sample3': [9.0, 4.0, 6.0],
        'sample4': [11.0, 7.0, 9.0]
    })


def test_infer_roots():
    # Test O-linked glycans
    o_glycans = {"GalNAc(b1-3)Gal", "Fuc(a1-2)GalNAc"}
    roots = infer_roots(frozenset(o_glycans))
    assert "GalNAc" in roots
    assert "Fuc" in roots
    # Test free glycans
    free_glycans = {"Gal(b1-4)Glc-ol", "Gal(b1-4)GlcNAc-ol"}
    roots = infer_roots(frozenset(free_glycans))
    assert "Gal(b1-4)Glc-ol" in roots
    assert "Gal(b1-4)GlcNAc-ol" in roots
    # Test N-linked glycans
    n_glycans = {"Neu5Ac(a2-3)Gal(b1-4)GlcNAc(b1-2)Man(a1-3)[Man(a1-6)]Man(b1-4)GlcNAc(b1-4)GlcNAc"}
    roots = infer_roots(frozenset(n_glycans))
    assert "Man(b1-4)GlcNAc(b1-4)GlcNAc" in roots
    # Test glycolipids
    glycolipids = {"Neu5Ac(a2-3)Gal(b1-4)Glc1Cer", "Gal(b1-4)GlcNAc(b1-3)Gal(b1-4)Glc1Cer"}
    roots = infer_roots(frozenset(glycolipids))
    assert "Glc1Cer" in roots
    # Test poorly formatted glycolipids
    glycolipids = {"Neu5Ac(a2-3)Gal(b1-4)Glc", "Gal(b1-4)GlcNAc(b1-3)Gal(b1-4)Glc"}
    roots = infer_roots(frozenset(glycolipids))
    assert "Gal(b1-4)Glc" in roots
    # Test fallback case (unrecognized glycan class)
    unknown_glycans = {"XyzUnknownStructure", "SomeOtherUnknownFormat"}
    roots = infer_roots(frozenset(unknown_glycans))
    assert len(roots) == 0  # Returns empty frozenset


def test_get_edge_weight_by_abundance(sample_network):
    weighted = get_edge_weight_by_abundance(sample_network)
    assert isinstance(weighted, nx.DiGraph)
    assert all("capacity" in data for _, _, data in weighted.edges(data=True))
    assert all(isinstance(data["capacity"], (int, float))
              for _, _, data in weighted.edges(data=True))


def test_find_diamonds(simple_glycans):
    net = construct_network(simple_glycans)
    diamonds = find_diamonds(net)
    assert isinstance(diamonds, list)
    assert len(diamonds) > 0
    assert all(isinstance(d, dict) for d in diamonds)
    assert all(len(d) >= 4 for d in diamonds)  # Diamond should have at least 4 nodes
    diamonds = find_diamonds(net_dic['Lama_pacos'], nb_intermediates = 4)
    # With more than two intermediates, cross-connected shapes are not diamonds
    wide = construct_network(['GlcNAc', 'Gal(b1-4)GlcNAc', 'Gal(b1-4)[Fuc(a1-3)]GlcNAc',
                              'Neu5Ac(a2-3)Gal(b1-4)GlcNAc', 'Neu5Ac(a2-3)Gal(b1-4)[Fuc(a1-3)]GlcNAc'])
    assert isinstance(find_diamonds(wide, nb_intermediates = 4), list)
    try:
        diamonds = find_diamonds(net, nb_intermediates=3)
        return False
    except ValueError:
        pass


def test_trace_diamonds(simple_glycans):
    net = construct_network(simple_glycans)
    species_list = ["species1"]
    network_dic = {"species1": net}
    results = trace_diamonds(net, species_list, network_dic)
    assert isinstance(results, pd.DataFrame)
    assert "probability" in results.columns
    assert len(results) > 0
    # an intermediate can dominate because its path is preferred or because nothing consumes it downstream
    assert {'out_degree', 'onward_capacity', 'n_descendants'} <= set(results.columns)
    assert (results.out_degree >= 0).all() and (results.n_descendants >= results.out_degree).all()
    assert results.onward_capacity.isna().all()  # no capacities on this network, so nothing to report
    weighted = get_edge_weight_by_abundance(net, root = "Gal(b1-4)Glc-ol")
    results = trace_diamonds(weighted, species_list, {"species1": weighted})
    assert np.isfinite(results.loc[results.out_degree > 0, 'onward_capacity']).all()
    assert results.loc[results.out_degree == 0, 'onward_capacity'].isna().all()
    empty = construct_network(['Gal(b1-4)Glc-ol', 'GlcNAc(b1-3)Gal(b1-4)Glc-ol'])  # no diamonds at all
    results = trace_diamonds(empty, species_list, {"species1": empty})
    assert results.empty and {'out_degree', 'onward_capacity', 'n_descendants'} <= set(results.columns)


def test_get_maximum_flow(sample_network):
    sample_network = get_edge_weight_by_abundance(sample_network, root = "Gal(b1-4)Glc-ol")
    flow_results = get_maximum_flow(sample_network,
                                  source="Gal(b1-4)Glc-ol")
    assert isinstance(flow_results, dict)
    assert all("flow_value" in data for data in flow_results.values())
    assert all("flow_dict" in data for data in flow_results.values())
    assert all(isinstance(data["flow_value"], (int, float))
              for data in flow_results.values())
    # Without capacities every edge would be unbounded, so they are derived from abundance first; one sink can be given as a string
    uncapped = sample_network.copy()
    for _, _, d in uncapped.edges(data = True):
        d.pop('capacity', None)
    sink = "Neu5Ac(a2-3)[Neu5Ac(a2-6)]Gal(b1-4)Glc-ol"
    single = get_maximum_flow(uncapped, source = "Gal(b1-4)Glc-ol", sinks = sink)
    assert list(single) == [sink] and single[sink]["flow_value"] == pytest.approx(flow_results[sink]["flow_value"])
    # the value is the exact maximum, rounded once: adding 1 + 1 onto 1e16 in floats in any order gives 1e16
    exact = nx.DiGraph()
    for mid, cap in (('a', 1e16), ('b', 1.0), ('c', 1.0)):
        exact.add_edge('r', mid, capacity = cap)
        exact.add_edge(mid, 't', capacity = cap)
    assert get_maximum_flow(exact, source = 'r')['t']['flow_value'] == 1e16 + 2


def test_get_reaction_flow(sample_network):
    sample_network = get_edge_weight_by_abundance(sample_network, root = "Gal(b1-4)Glc-ol")
    flow_results = get_maximum_flow(sample_network,
                                  source="Gal(b1-4)Glc-ol")
    reaction_flows = get_reaction_flow(sample_network, flow_results, aggregate="sum")
    assert isinstance(reaction_flows, dict)
    assert len(reaction_flows) > 0
    assert all(isinstance(v, (int, float)) for v in reaction_flows.values())
    reaction_flows = get_reaction_flow(sample_network, flow_results, aggregate="mean")


def test_process_ptm():
    glycans = ["Gal(b1-4)Glc3S-ol", "Gal(b1-4)Glc-ol"]
    stem_lib = get_stem_lib(get_lib(glycans))
    edges, labels = process_ptm(glycans, {}, stem_lib)
    if edges:  # If PTMs were found
        assert len(edges) == len(labels)
        assert all(isinstance(e, tuple) for e in edges)
        assert all(isinstance(l, str) for l in labels)


def test_get_differential_biosynthesis(abundance_data):
    results = get_differential_biosynthesis(
        abundance_data,
        group1=['sample1', 'sample2'],
        group2=['sample3', 'sample4'],
        analysis="reaction"
    )
    assert isinstance(results, pd.DataFrame)
    assert "Log2FC" in results.columns
    assert "p-val" in results.columns
    assert "significant" in results.columns
    assert len(results) > 0
    # A lone flow that does not change stays in the results, untouched by 0 / 0
    still = get_differential_biosynthesis(abundance_data, group1 = [1, 2], group2 = [3, 4], analysis = 'flow', paired = True)
    assert len(still) == 1 and still['p-val'].iloc[0] == 1 and still['Effect size'].iloc[0] == 0
    # One glycan split over two rows (isomer peaks) counts with its whole abundance, not only its last row
    branched = pd.DataFrame(np.random.default_rng(1).random((5, 6)) * 10, columns = [f's{i}' for i in range(6)])
    branched.insert(0, 'glycan', ['Gal(b1-4)Glc-ol', 'Fuc(a1-2)Gal(b1-4)Glc-ol', 'Gal(b1-4)[Fuc(a1-3)]Glc-ol',
                                  'Fuc(a1-2)Gal(b1-4)[Fuc(a1-3)]Glc-ol', 'Neu5Ac(a2-3)Gal(b1-4)Glc-ol'])
    split = branched.iloc[[1, 1]].copy()
    split.iloc[:, 1:] = split.iloc[:, 1:] / 2
    split = pd.concat([branched.iloc[[0]], split, branched.iloc[2:]]).reset_index(drop = True)
    for analysis in ("reaction", "flow"):
        whole = get_differential_biosynthesis(branched, group1 = ['s0', 's1', 's2'], group2 = ['s3', 's4', 's5'], analysis = analysis)
        halves = get_differential_biosynthesis(split, group1 = ['s0', 's1', 's2'], group2 = ['s3', 's4', 's5'], analysis = analysis)
        pd.testing.assert_frame_equal(whole, halves.loc[whole.index])
    # Biosynthetic steps: core 1 alpha1-2 fucosylation 2.5-fold up in group 2, and missing from four non-secretor-like samples (two per group). As a step
    # (H type 3 over its parent) the increase is buried in the non-secretor variance; with secretor status as covariate it is the clearest step
    rng = np.random.default_rng(0)
    oglycans = ['Gal(b1-3)GalNAc', 'Fuc(a1-2)Gal(b1-3)GalNAc', 'Neu5Ac(a2-3)Gal(b1-3)GalNAc', 'Gal(b1-3)[Neu5Ac(a2-6)]GalNAc', 'Neu5Ac(a2-3)Gal(b1-3)[Neu5Ac(a2-6)]GalNAc',
                'Gal(b1-3)[GlcNAc(b1-6)]GalNAc', 'Gal(b1-3)[Gal(b1-4)GlcNAc(b1-6)]GalNAc', 'Fuc(a1-2)Gal(b1-3)[Gal(b1-4)GlcNAc(b1-6)]GalNAc', 'GlcNAc(b1-3)GalNAc',
                'Gal(b1-4)GlcNAc(b1-3)GalNAc']
    samples = [f's{i}' for i in range(16)]
    X = 2 ** (rng.normal(3, 0.5, (len(oglycans), 1)) + rng.normal(0, 0.25, (len(oglycans), 16)))
    X[[1, 7], 8:] *= 2.5
    non = np.isin(np.arange(16), [0, 1, 8, 9])
    X[np.ix_([1, 7], np.flatnonzero(non))] /= 30
    odf = pd.DataFrame(X, columns = samples)
    odf.insert(0, 'glycan', oglycans)
    cov = pd.Series(np.where(non, 'non', 'sec'), index = samples)
    plain = get_differential_biosynthesis(odf, group1 = samples[:8], group2 = samples[8:], analysis = 'steps')
    adjusted = get_differential_biosynthesis(odf, group1 = samples[:8], group2 = samples[8:], analysis = 'steps', covariates = cov)
    assert not plain.loc['H_type3', 'significant'] and adjusted.index[0] == 'H_type3' and adjusted.loc['H_type3', 'significant'] and adjusted.loc['H_type3', 'Log2FC'] > 0.9
    assert adjusted.attrs['test'] == 'moderated t-test with covariates' and 'with covariates' in get_differential_biosynthesis(odf, group1 = samples[:8], group2 = samples[8:], covariates = cov).attrs['test']
    with pytest.raises(ValueError, match = "paired"):
        get_differential_biosynthesis(odf, group1 = samples[:8], group2 = samples[8:], analysis = 'steps', paired = True, covariates = cov)
    # a formula fits the same model, with secretor status beside the group
    meta = pd.DataFrame({'group': ['a'] * 8 + ['b'] * 8, 'secretor': cov}, index = samples)
    by_formula = get_differential_biosynthesis(odf, analysis = 'steps', formula = '~ group + secretor', metadata = meta)
    assert np.allclose(by_formula.loc[adjusted.index, 'p-val'], adjusted['p-val'], rtol = 1e-10) and by_formula.attrs['test'] == 'moderated t-test of group: b vs a'
    # glycans may sit in the index
    pd.testing.assert_frame_equal(get_differential_biosynthesis(odf.set_index('glycan'), analysis = 'steps', formula = '~ group + secretor', metadata = meta), by_formula)
    pd.testing.assert_frame_equal(get_differential_biosynthesis(odf.set_index('glycan'), group1 = samples[:8], group2 = samples[8:], analysis = 'steps'), plain)
    # a random intercept per pair equals the paired call, whose effect sizes are in standard deviations of the differences within pairs
    meta['subject'] = [f'p{i}' for i in range(8)] * 2
    paired_call = get_differential_biosynthesis(odf, group1 = samples[:8], group2 = samples[8:], analysis = 'steps', paired = True)
    by_formula = get_differential_biosynthesis(odf, analysis = 'steps', formula = '~ group + (1 | subject)', metadata = meta, contrast = ('group', 'b', 'a')).loc[paired_call.index]
    assert np.allclose(by_formula['p-val'], paired_call['p-val'], rtol = 1e-10) and np.allclose(by_formula['Effect size'], paired_call['Effect size'] * 2 ** 0.5, rtol = 1e-10)
    with pytest.raises(ValueError, match = 'replaces group1'):
        get_differential_biosynthesis(odf, group1 = samples[:8], group2 = samples[8:], formula = '~ group', metadata = meta)
    results = get_differential_biosynthesis(
        abundance_data,
        group1=[1,2],
        group2=[3,4],
        analysis="flow",
        paired=True
    )
    try:
        results = get_differential_biosynthesis(
            abundance_data,
            group1=[1,2],
            group2=[3,4],
            analysis="wrong",
            paired=True
            )
        return False
    except ValueError:
        pass


def test_deorphanize_edge_labels(sample_network):
    # Remove some edge labels
    edge_list = list(sample_network.edges())[0:2]
    for edge in edge_list:
        del sample_network.edges[edge]["diffs"]
    labeled = deorphanize_edge_labels(sample_network, {})
    assert isinstance(labeled, nx.DiGraph)
    assert all("diffs" in data for _, _, data in labeled.edges(data=True))


def test_get_differential_biosynthesis_longitudinal(abundance_data):
    # Add ID column for longitudinal analysis
    abundance_data = abundance_data.copy().set_index('glycan').T
    abundance_data['ID'] = ['p1_t1_1', 'p1_t2_1', 'p2_t1_1', 'p2_t2_1']
    results = get_differential_biosynthesis(
        abundance_data,
        group1=['t1', 't2'],
        longitudinal=True,
        id_column='ID'
    )
    assert isinstance(results, pd.DataFrame)
    assert "F-statistic" in results.columns
    assert "Direction" in results.columns
    assert "Average Slope" in results.columns
    assert len(results) > 0
    abundance_data['ID'] = ['p1_tpre_1', 'p1_tpost_1', 'p2_tpre_1', 'p2_tpost_1']  # time points without a number keep the order they are given in
    assert len(get_differential_biosynthesis(abundance_data, group1 = ['tpre', 'tpost'], longitudinal = True, id_column = 'ID')) == len(results)


def test_process_ptm_with_multiple_ptms():
    glycans = ["Gal(b1-4)Glc3S6S-ol", "Gal(b1-4)Glc-ol", "Gal(b1-4)Glc6S-ol"]
    stem_lib = get_stem_lib(get_lib(glycans))
    edges, labels = process_ptm(glycans, {}, stem_lib)
    if edges:
        assert len(edges) > 1  # Should find multiple PTM edges
        assert all(isinstance(e, tuple) for e in edges)
        assert all(isinstance(l, str) for l in labels)


def test_get_maximum_flow_with_no_path(sample_network):
    # Add isolated node with no path from source
    sample_network.add_node("IsolatedGlycan", virtual=0, abundance=1.0)
    sample_network = get_edge_weight_by_abundance(sample_network, root = "Gal(b1-4)Glc-ol")
    with pytest.warns(UserWarning, match = "could not be reached"):
        flow_results = get_maximum_flow(sample_network,
                                        source="Gal(b1-4)Glc-ol",
                                        sinks=["IsolatedGlycan"])
    assert isinstance(flow_results, dict)
    assert len(flow_results) == 0  # Should return empty dict for unreachable sink
    with pytest.raises(ValueError, match = 'not a node'):
        get_maximum_flow(sample_network, source = 'NotAGlycan')
    tiny = nx.DiGraph([('a', 'b', {'capacity': np.float32(0.5)}), ('b', 'c', {'capacity': np.float32(0.35)})])
    assert np.isclose(get_maximum_flow(tiny, source = 'a')['c']['flow_value'], 0.35)


@pytest.fixture
def simple_networks():
    # Create two simple test networks
    network_a = nx.Graph()
    network_a.add_nodes_from(['A', 'B', 'C'], virtual=0)
    network_a.add_edges_from([('A', 'B'), ('B', 'C')])
    network_b = nx.Graph()
    network_b.add_nodes_from(['B', 'C', 'D'], virtual=0)
    network_b.add_edges_from([('B', 'C'), ('C', 'D')])
    return network_a, network_b


@pytest.fixture
def networks_with_virtuals():
    # Create networks with virtual nodes
    network_a = nx.Graph()
    network_a.add_nodes_from(['A', 'B', 'V1', 'V3'])
    network_a.add_edges_from([('A', 'V1'), ('V1', 'B'), ('V3', 'V1')])
    nx.set_node_attributes(network_a, {'A': 0, 'B': 0, 'V1': 1, 'V3': 0}, 'virtual')
    network_b = nx.Graph()
    network_b.add_nodes_from(['B', 'C', 'V1', 'V2', 'V3'])
    network_b.add_edges_from([('B', 'V1'), ('V1', 'C'), ('C', 'V2'), ('V3', 'V1')])
    nx.set_node_attributes(network_b, {'B': 0, 'C': 0, 'V1': 1, 'V2': 1, 'V3': 1}, 'virtual')
    return network_a, network_b


@pytest.fixture
def mock_df_enzyme():
    # Create mock enzyme mapping data
    data = {
        'monolink': ['Gal(b1-4)', 'GlcNAc(b1-3)', 'Fuc(a1-2)'],
        'glycoenzyme': ['B4GALT1', 'B3GNT2', 'FUT2'],
        'glycoclass': ['B4GALT', 'B3GNT', 'FUT']
    }
    return pd.DataFrame(data)


def test_network_alignment_basic(simple_networks):
    network_a, network_b = simple_networks
    combined = network_alignment(network_a, network_b)
    # Test node presence
    assert set(combined.nodes()) == {'A', 'B', 'C', 'D'}
    # Test edge presence
    assert ('A', 'B') in combined.edges()
    assert ('B', 'C') in combined.edges()
    assert ('C', 'D') in combined.edges()
    # Test node colors
    node_colors = nx.get_node_attributes(combined, 'origin')
    assert node_colors['A'] == 'a1'  # only in network_a
    assert node_colors['B'] == 'muted'  # in both networks
    assert node_colors['D'] == 'b1'  # only in network_b


def test_network_alignment_empty():
    empty_network = nx.Graph()
    network = nx.Graph()
    network.add_nodes_from(['A', 'B'])
    network.add_edge('A', 'B')
    combined = network_alignment(empty_network, network)
    assert set(combined.nodes()) == {'A', 'B'}
    assert ('A', 'B') in combined.edges()


def test_infer_virtual_nodes_basic(networks_with_virtuals):
    network_a, network_b = networks_with_virtuals
    inferred_a, inferred_b = infer_virtual_nodes(network_a, network_b)
    # Test structure of returned tuples
    assert len(inferred_a) == 2  # (inferred nodes, supported nodes)
    assert len(inferred_b) == 2
    # Test virtual node inference
    assert 'V1' in inferred_a[1]  # V1 is shared virtual between networks
    assert 'V3' in inferred_b[0]  # V3 is virtual in network_b and observed in network_a


def test_retrieve_inferred_nodes():
    network = nx.Graph()
    network.add_nodes_from(['A', 'B', 'V1', 'V2'])
    nx.set_node_attributes(network, {'A': 0, 'B': 0, 'V1': 2, 'V2': 2}, 'virtual')
    # Test without species parameter
    inferred = retrieve_inferred_nodes(network)
    assert set(inferred) == {'V1', 'V2'}
    # Test with species parameter
    inferred_with_species = retrieve_inferred_nodes(network, species='test_species')
    assert isinstance(inferred_with_species, dict)
    assert 'test_species' in inferred_with_species
    assert set(inferred_with_species['test_species']) == {'V1', 'V2'}


def test_monolink_to_glycoenzyme(mock_df_enzyme):
    # Test condensed mode
    assert monolink_to_glycoenzyme('Gal(b1-4)', mock_df_enzyme, mode='condensed') == 'B4GALT'
    assert monolink_to_glycoenzyme('GlcNAc(b1-3)', mock_df_enzyme, mode='condensed') == 'B3GNT'
    # Test full mode
    assert monolink_to_glycoenzyme('Gal(b1-4)', mock_df_enzyme, mode='full') == 'B4GALT1'
    assert monolink_to_glycoenzyme('Fuc(a1-2)', mock_df_enzyme, mode='full') == 'FUT2'
    # Test unknown monolink
    assert monolink_to_glycoenzyme('Unknown(x1-1)', mock_df_enzyme) == 'Unknown(x1-1)'


def test_monolink_to_glycoenzyme_empty_df():
    empty_df = pd.DataFrame(columns=['monolink', 'glycoenzyme', 'glycoclass'])
    edge_label = 'Gal(b1-4)'
    assert monolink_to_glycoenzyme(edge_label, empty_df) == edge_label


@pytest.fixture
def flow_network():
    """Create a simple directed network with capacities for flow testing"""
    network = nx.DiGraph()
    # Add nodes
    nodes = ['A', 'B', 'C', 'D', 'E']
    network.add_nodes_from(nodes)
    # Add edges with capacities
    edges_with_capacity = [
        ('A', 'B', {'capacity': 5.0}),
        ('A', 'C', {'capacity': 3.0}),
        ('B', 'D', {'capacity': 4.0}),
        ('C', 'D', {'capacity': 2.0}),
        ('C', 'E', {'capacity': 2.0}),
        ('D', 'E', {'capacity': 3.0})
    ]
    network.add_edges_from(edges_with_capacity)
    # Add abundance attributes
    nx.set_node_attributes(network, {
        'A': 10.0, 'B': 5.0, 'C': 3.0, 'D': 4.0, 'E': 2.0
    }, 'abundance')
    return network


@pytest.fixture
def glycan_extension_data():
    """Create test data for glycan extension functions"""
    # Sample glycans and their graph representations
    test_glycans = {
        "Gal(b1-4)Glc": glycan_to_nxGraph("Gal(b1-4)Glc"),
        "Gal(b1-4)GlcNAc(b1-3)Gal(b1-4)Glc": glycan_to_nxGraph("Gal(b1-4)GlcNAc(b1-3)Gal(b1-4)Glc"),
        "Fuc(a1-2)Gal(b1-4)GlcNAc(b1-3)Gal(b1-4)Glc": glycan_to_nxGraph("Fuc(a1-2)Gal(b1-4)GlcNAc(b1-3)Gal(b1-4)Glc")
    }
    leaf_glycans = {"Gal(b1-4)GlcNAc(b1-3)Gal(b1-4)Glc"}
    new_glycans = {"Fuc(a1-2)Gal(b1-4)GlcNAc(b1-3)Gal(b1-4)Glc"}
    return test_glycans, leaf_glycans, new_glycans


def test_get_max_flow_path_basic(flow_network):
    """Test basic path finding in a flow network"""
    flow_dict = {
        'A': {'B': 4.0, 'C': 2.0},
        'B': {'D': 4.0},
        'C': {'D': 1.0, 'E': 1.0},
        'D': {'E': 2.0}
    }
    path = get_max_flow_path(flow_network, flow_dict, sink='E', source='A')
    # Should choose path A->B->D->E due to higher capacities
    assert path == [('A', 'B'), ('B', 'D'), ('D', 'E')]


def test_get_max_flow_path_no_path(flow_network):
    """Test behavior when no path exists"""
    flow_dict = {
        'A': {'B': 0.0, 'C': 0.0},
        'B': {'D': 0.0},
        'C': {'D': 0.0, 'E': 0.0},
        'D': {'E': 0.0}
    }
    flow_network.remove_edge('B', 'D')
    with pytest.raises(ValueError, match="no outgoing flow left"):
        get_max_flow_path(flow_network, flow_dict, sink='E', source='A')


def test_edges_for_extension(glycan_extension_data):
    """Test creation of edges between leaf and extended glycans"""
    graphs, leaf_glycans, new_glycans = glycan_extension_data
    edges, labels = edges_for_extension(leaf_glycans, new_glycans, graphs)
    # Should create edge from Gal(b1-4)GlcNAc(b1-3)Gal(b1-4)Glc to Fuc(a1-2)Gal(b1-4)GlcNAc(b1-3)Gal(b1-4)Glc
    assert len(edges) == 1
    assert edges[0][0] == "Gal(b1-4)GlcNAc(b1-3)Gal(b1-4)Glc"
    assert edges[0][1] == "Fuc(a1-2)Gal(b1-4)GlcNAc(b1-3)Gal(b1-4)Glc"
    # Check edge label (should be Fuc(a1-2))
    assert len(labels) == 1
    assert "Fuc(a1-2)" in labels[0]


def test_edges_for_extension_no_connections(glycan_extension_data):
    """Test behavior when no valid connections exist"""
    graphs, leaf_glycans, _ = glycan_extension_data
    # Try to connect to incompatible glycans
    incompatible_glycans = {"GalNAc(a1-3)GlcNAc"}
    edges, labels = edges_for_extension(leaf_glycans, incompatible_glycans, graphs)
    assert len(edges) == 0
    assert len(labels) == 0


def test_choose_leaves_to_extend_exact_match():
    """Test selection of leaves when exact composition match exists"""
    leaf_glycans = {
        "Gal(b1-4)Glc",
        "GlcNAc(b1-3)Gal(b1-4)Glc",
        "Fuc(a1-2)Gal(b1-4)Glc"
    }
    target_composition = {"Hex": 2, "HexNAc": 1}
    selected_leaves = choose_leaves_to_extend(leaf_glycans, target_composition)
    assert "GlcNAc(b1-3)Gal(b1-4)Glc" in selected_leaves
    assert len(selected_leaves) == 1


def test_choose_leaves_to_extend_closest_match():
    """Test selection of leaves closest to target composition"""
    leaf_glycans = {
        "Gal(b1-4)Glc",  # 2 Hex
        "GlcNAc(b1-3)Gal(b1-4)Glc"  # 2 Hex, 1 HexNAc
    }
    target_composition = {"Hex": 2, "HexNAc": 2}
    selected_leaves = choose_leaves_to_extend(leaf_glycans, target_composition)
    # Should select the glycan with HexNAc as it's closer to target
    assert "GlcNAc(b1-3)Gal(b1-4)Glc" in selected_leaves
    assert len(selected_leaves) == 1


def test_choose_leaves_to_extend_invalid_composition():
    """Test behavior with incompatible target composition"""
    leaf_glycans = {"Gal(b1-4)Glc"}
    target_composition = {"NeuAc": 1}  # Not present in any leaf
    selected_leaves = choose_leaves_to_extend(leaf_glycans, target_composition)
    assert len(selected_leaves) == 0


def test_choose_leaves_to_extend_multiple_equal():
    """Test selection when multiple leaves are equally close to target"""
    leaf_glycans = {
        "GlcNAc(b1-3)Gal(b1-4)Glc",
        "GlcNAc(b1-6)Gal(b1-4)Glc"
    }
    target_composition = {"Hex": 2, "HexNAc": 2}
    selected_leaves = choose_leaves_to_extend(leaf_glycans, target_composition)
    # Both glycans should be selected as they're equally close to target
    assert len(selected_leaves) == 2


@pytest.fixture
def evo_test_networks():
    """Create test networks for evolutionary pruning"""
    # Create main network
    glycans = ['Gal(b1-4)Glc-ol', "GlcNAc(b1-3)[GlcNAc(b1-6)]Gal(b1-4)Glc-ol", 'Fuc(a1-2)Gal(b1-4)Glc-ol']
    abundances = [100.0, 30.0, 50.0]
    main_net = construct_network(glycans, abundances = abundances)
    # Create comparison networks
    network_dic = {
        'species1': main_net.copy(),
        'species2': main_net.copy(),
        'species3': main_net.copy()
    }
    return main_net, network_dic


@pytest.fixture
def extension_test_network():
    """Create test network for extension"""
    glycans = ['Gal(b1-4)Glc-ol', "GlcNAc(b1-3)Gal(b1-4)Glc-ol", 'Fuc(a1-2)Gal(b1-4)Glc-ol']
    network = construct_network(glycans)
    return network


@pytest.fixture
def n_glycan_network():
    """Create test network for extension"""
    glycans = ['Man(a1-2)Man(a1-3)[Man(a1-3)[Man(a1-6)]Man(a1-6)]Man(b1-4)GlcNAc(b1-4)GlcNAc',
               'GlcNAc(b1-2)Man(a1-3)[GlcNAc(b1-2)Man(a1-6)]Man(b1-4)GlcNAc(b1-4)GlcNAc',
               'Neu5Ac(a2-6)Gal(b1-4)GlcNAc(b1-2)Man(a1-3)[Gal(b1-4)GlcNAc(b1-2)Man(a1-6)]Man(b1-4)GlcNAc(b1-4)GlcNAc',
               'Neu5Ac(a2-6)Gal(b1-4)GlcNAc(b1-2)Man(a1-3)[Neu5Gc(a2-3)Gal(b1-4)GlcNAc(b1-2)Man(a1-6)]Man(b1-4)GlcNAc(b1-4)[dHex(a1-6)]GlcNAc']
    network = construct_network(glycans)
    return network


def test_evoprune_network_basic(evo_test_networks):
    """Test basic evolutionary pruning functionality"""
    main_net, network_dic = evo_test_networks
    pruned_net = evoprune_network(
        main_net,
        network_dic=network_dic,
        species_list=['species1', 'species2', 'species3'],
        threshold=0.01
    )
    # Check that network is still connected
    assert nx.is_weakly_connected(pruned_net)
    # Check that root node is preserved
    assert 'Gal(b1-4)Glc-ol' in pruned_net.nodes()
    # Check virtual node attributes
    virtual_nodes = [n for n, d in pruned_net.nodes(data = True) if d.get('virtual') == 1]
    for vnode in virtual_nodes:
        assert pruned_net.nodes[vnode].get('abundance', 0) > 0
    # Without a network_dic, the shipped species networks are used
    assert evoprune_network(main_net) is not None


def test_evoprune_network_threshold(evo_test_networks):
    """Test threshold-based pruning"""
    main_net, network_dic = evo_test_networks
    # Set high threshold to force pruning
    pruned_net = evoprune_network(
        main_net,
        network_dic=network_dic,
        threshold=0.5
    )
    # Check that low-abundance virtual nodes are removed
    virtual_nodes = [n for n, d in pruned_net.nodes(data=True) if d.get('virtual') == 1]
    assert len(virtual_nodes) < len([n for n, d in main_net.nodes(data=True) if d.get('virtual') == 1])


def test_extend_network_basic(extension_test_network):
    """Test basic network extension"""
    extended_net, new_glycans = extend_network(
        extension_test_network,
        steps=1,
        to_extend="all"
    )
    # Check that network grew
    assert len(extended_net.nodes()) > len(extension_test_network.nodes())
    assert len(new_glycans) > 0
    # Check that new glycans are connected to existing ones
    for new_glycan in new_glycans:
        paths = nx.single_source_shortest_path(extended_net, 'Gal(b1-4)Glc-ol')
        assert any(new_glycan in path for path in paths.values())
    extended_net, new_glycans = extend_network(
        extension_test_network,
        steps=1,
        to_extend="all",
        strict_context=True
    )
    # prioritizing ranks the same candidates by the flow reaching them, without changing which candidates are produced
    _, plain = extend_network(extension_test_network, steps = 1, to_extend = "all")
    _, ranked = extend_network(extension_test_network, steps = 1, to_extend = "all", prioritize = True)
    assert isinstance(ranked, dict) and set(ranked) == set(plain)
    assert list(ranked.values()) == sorted(ranked.values(), reverse = True) and all(v > 0 for v in ranked.values())
    abundant = extension_test_network.copy()
    nx.set_node_attributes(abundant, {'Gal(b1-4)Glc-ol': 100.0, 'GlcNAc(b1-3)Gal(b1-4)Glc-ol': 50.0, 'Fuc(a1-2)Gal(b1-4)Glc-ol': 0.5}, 'abundance')
    _, ranked_ab = extend_network(abundant, steps = 1, to_extend = "all", prioritize = True)
    assert set(ranked_ab) == set(ranked) and max(ranked_ab.values()) > max(
        ranked.values())  # abundances feed the ranking
    rootless = nx.DiGraph()
    rootless.add_edge('Gal(b1-4)Gal', 'Gal(b1-4)Gal(b1-4)Gal', diffs = 'Gal(b1-4)')
    nx.set_node_attributes(rootless, 0, 'virtual')
    with pytest.raises(ValueError):  # no root means no flow to rank by
        extend_network(rootless, prioritize = True)


def test_extend_network_specific_target(extension_test_network):
    """Test network extension toward specific target"""
    target_composition = {"Hex": 2, "HexNAc": 2}
    extended_net, new_glycans = extend_network(
        extension_test_network,
        steps=1,
        to_extend=target_composition
    )
    # Check that at least one new glycan moves closer to target composition
    assert any(
        sum((Counter(target_composition) - Counter(glycan_to_composition(g))).values()) <
        sum((Counter(target_composition) - Counter(glycan_to_composition('Gal(b1-4)Glc-ol'))).values())
        for g in new_glycans
    )
    target_composition = "H2N1"
    extended_net, new_glycans = extend_network(
        extension_test_network,
        steps = 1,
        to_extend = target_composition
    )
    extended_net, new_glycans, _ = extend_network(
        extension_test_network,
        steps = 2,
        to_extend = "H2N2",
        auto_steps = True,
        strict_context = True
    )


def test_extend_network_specific_leaf(extension_test_network):
    """Test network extension from specific leaf"""
    leaf_to_extend = 'GlcNAc(b1-3)Gal(b1-4)Glc-ol'
    extended_net, new_glycans = extend_network(
        extension_test_network,
        steps=1,
        to_extend=leaf_to_extend
    )
    # Check that new glycans are extensions of specified leaf
    for new_glycan in new_glycans:
        assert subgraph_isomorphism(new_glycan, leaf_to_extend)


@patch('glycowork.motif.draw.is_jupyter', return_value = True)
def test_plot_network_basic(mock_jupyter, evo_test_networks):
    """Test basic network plotting functionality"""
    main_net, _ = evo_test_networks
    plot = plot_network(main_net, plot_format = 'kamada_kawai', draw_glycans = False)
    # one hoverable circle per node, plus hoverable reactions
    assert plot.data.count('<circle') == len(main_net) and 'Reaction: ' in plot.data
    # Test without edge labels
    plot = plot_network(main_net, plot_format = 'kamada_kawai', edge_label_draw = False, draw_glycans = False)
    assert '<text ' not in plot.data


@patch('glycowork.motif.draw.is_jupyter', return_value = True)
def test_plot_network_n(mock_jupyter, n_glycan_network):
    """Test basic network plotting functionality for N-glycans"""
    plot = plot_network(n_glycan_network, plot_format = 'spring', draw_glycans = False)
    assert plot.data.count('<circle') == len(n_glycan_network) and 'Reaction: ' in plot.data
    # Test without edge labels
    plot = plot_network(n_glycan_network, plot_format = 'spring', edge_label_draw = False, draw_glycans = False)
    assert '<text ' not in plot.data


@patch('glycowork.motif.draw.is_jupyter', return_value = True)
def test_plot_network_with_edge_labels(mock_jupyter, evo_test_networks):
    """Test network plotting with edge labels"""
    main_net, _ = evo_test_networks
    plot = plot_network(main_net, plot_format = 'kamada_kawai', edge_label_draw = True, draw_glycans = False)
    assert '<text ' in plot.data


@patch('glycowork.motif.draw.is_jupyter', return_value = True)
def test_plot_network_with_lfc(mock_jupyter, evo_test_networks):
    """Test network plotting with log fold change data"""
    lfc_dict = {'Fuc(a1-2)': 1.5, 'GlcNAc(b1-3)': -0.5}
    main_net, _ = evo_test_networks
    plot = plot_network(main_net, plot_format = 'kamada_kawai', edge_label_draw = True, lfc_dict = lfc_dict, draw_glycans = False)
    assert '<circle' in plot.data and '<marker' in plot.data


@patch('glycowork.motif.draw.is_jupyter', return_value = True)
def test_plot_network_layouts(mock_jupyter, evo_test_networks):
    """Test different layout options with fallback handling"""
    # Test kamada_kawai and spring layouts which don't require external dependencies
    safe_layouts = ['kamada_kawai', 'spring']
    main_net, _ = evo_test_networks
    for layout in safe_layouts:
        plot = plot_network(main_net, plot_format = layout, draw_glycans = False)
        assert plot is not None
    # Test pydot2 layout with proper error handling
    try:
        with suppress_pydot_warnings():
            plot = plot_network(main_net, plot_format = 'pydot2', draw_glycans = False)
            assert plot is not None
    except (ImportError, FileNotFoundError):
        print("Graphviz not installed, skipping pydot2 layout test")


def test_plot_network_static_figure(tmp_path, evo_test_networks, mock_show):
    """Test the saved static figure, with and without SNFG node labels"""
    main_net, _ = evo_test_networks
    plot_network(main_net, plot_format = 'kamada_kawai', filepath = tmp_path / 'net.svg', draw_glycans = False)
    assert (tmp_path / 'net.svg').exists()
    plot_network(main_net, plot_format = 'kamada_kawai', filepath = tmp_path / 'net_snfg.svg')
    assert (tmp_path / 'net_snfg.svg').exists()
    # node labels are viscose glyphs, drawn in the figure itself, in every format
    for compact, maker in ((False, 'glycan'), (True, 'glycan_compact')):
        with patch('viscose.Figure.save', autospec = True) as mock_save:
            plot_network(main_net, plot_format = 'kamada_kawai', filepath = tmp_path / 'net_snfg.png', compact = compact)
        notes = [a for a in mock_save.call_args[0][0].axes[0].artists if a['kind'] == 'text' and a['s'] in main_net]
        assert len(notes) == len(main_net) and {a['glyph'] for a in notes} == {maker}
    plot_network(main_net, plot_format = 'kamada_kawai', filepath = tmp_path / 'net_titled.svg', draw_glycans = False, title = 'Milk')
    assert (tmp_path / 'net_titled.svg').exists()
    with pytest.raises(ValueError):
        plot_network(main_net, plot_format = 'kamada_kawai', filepath = tmp_path / 'x.svg', glycan_size = 'huge')
    # without a filepath the SNFG figure is handed back for Jupyter to render, as viscose's interactive SVG, whose
    # hover table names every glycan and reaction
    with patch('glycowork.motif.draw.is_jupyter', return_value = True):
        out = plot_network(main_net, plot_format = 'kamada_kawai')
    assert out is not None and '<svg' in out.data and '<script>' in out.data
    # one SVG for both themes: the notebook's following its own theme switch, the static twin for Markdown renderers
    # (nbdev's README) following its reader's system
    from glycowork.motif.draw import DARK_PAGES
    assert f':is({DARK_PAGES}) #vc' in out.data and 'prefers-color-scheme' not in out.data
    assert '<script' not in out._repr_svg_() and 'prefers-color-scheme' in out._repr_svg_()
    import json
    texts = set(json.loads(re.search(r'var T = (.*?), word = ', out.data).group(1))[0])
    assert {str(n) for n in main_net.nodes} <= texts
    assert {d for d in nx.get_edge_attributes(main_net, 'diffs').values() if d} <= texts
    # ...and outside Jupyter it is shown instead of vanishing
    mock_show.reset_mock()
    with patch('glycowork.motif.draw.is_jupyter', return_value = False):
        plot_network(main_net, plot_format = 'kamada_kawai')
    mock_show.assert_called_once()
    # a network pruned down to nothing still gets its (empty) figure
    plot_network(nx.DiGraph(), filepath = tmp_path / 'empty.svg')
    assert (tmp_path / 'empty.svg').exists()


def test_finish_interactive_shows_both_themes_in_a_notebook(mock_show):
    """In a notebook, an interactive figure is one SVG for both themes: the interactive one follows the page's own theme switch, the static one, which Markdown renderers take, its reader's system"""
    from glycowork.motif.draw import finish, subplots, DARK_PAGES
    fig, ax = subplots()
    ax.scatter([0, 1, 2], [1, 0, 2], names = ['a', 'b', 'c'])
    with patch('glycowork.motif.draw.is_jupyter', return_value = True), patch('IPython.display.display') as mock_display:
        finish(fig, interactive = True)
    bundle = mock_display.call_args[0][0]
    assert mock_display.call_args[1] == {'raw': True} and not mock_show.called
    assert '<script' not in bundle['image/svg+xml'] and 'prefers-color-scheme' in bundle['image/svg+xml']
    assert '<script' in bundle['text/html'] and f':is({DARK_PAGES}) #vc' in bundle['text/html']
    assert 'prefers-color-scheme' not in bundle['text/html']


def test_plot_network_no_notebook(evo_test_networks):
    """Outside Jupyter the interactive plot is written to a temporary HTML file and opened in the browser"""
    from urllib.request import url2pathname
    from urllib.parse import urlparse
    main_net, _ = evo_test_networks
    with patch('glycowork.motif.draw.is_jupyter', return_value = False), patch('webbrowser.open') as mock_open:
        assert plot_network(main_net, plot_format = 'kamada_kawai', draw_glycans = False, title = 'Milk') is None
    page = Path(url2pathname(urlparse(mock_open.call_args[0][0]).path))
    text = page.read_text(encoding = 'utf-8')
    page.unlink()
    assert '<title>Milk</title>' in text and 'Node: ' in text and '<script>' in text


def test_add_high_man_removal(evo_test_networks):
    main_net, _ = evo_test_networks
    network = add_high_man_removal(main_net)
    assert len(main_net.edges()) == len(network.edges())


def test_net_dic():
    assert len(net_dic) > 0


def test_find_ptm():
    assert find_ptm("Gal(b1-4)Glc-ol", ["Gal(b1-4)GlcNAc(b1-3)Gal(b1-4)Glc-ol", "Gal(b1-4)Glc-ol"], {}, {}) == 0
    from glycowork.motif.tokenization import stem_lib
    assert find_ptm("Sug(b1-4)Gal6S(b1-4)Glc-ol", ["Gal(b1-4)GlcNAc(b1-3)Gal(b1-4)Glc-ol", "Gal(b1-4)Glc-ol"], {}, stem_lib) == 0
    assert find_ptm("Gal(b1-4)Gal6S(b1-4)Glc-ol", ["Gal(b1-4)GlcNAc(b1-3)Gal(b1-4)Glc-ol", "Gal(b1-4)Glc-ol"], {}, stem_lib)[1] == "6S"


_GLYCANS = [
  "Gal(b1-4)Glc-ol",
  "Gal(b1-3)Gal(b1-4)Glc-ol",
  "Fuc(a1-2)Gal(b1-4)Glc-ol",
  "Gal(b1-4)GlcNAc(b1-3)Gal(b1-4)Glc-ol",
]
_RNG = np.random.default_rng(42)
_EXPECTED_COLS = {"group1_mean", "group2_mean", "difference", "t_statistic", "p_val", "cohens_d", "shared_model_difference",
                  "shared_model_p_val", "shared_model_p_val_permutation", "null_sd", "n_rewired_glycans", "n_rewired_up",
                  "group1_name", "group2_name", "n_glycans_scored", "n_glycans_observed", "coverage", "dropped",
                  "group1_scores", "group2_scores", "shared_group1_scores", "shared_group2_scores"}


def _make_df(n=5):
  cols = [f"g1_{i}" for i in range(n)] + [f"g2_{i}" for i in range(n)]
  data = _RNG.dirichlet(np.ones(len(_GLYCANS)), size=len(cols)).T * 100
  return pd.DataFrame(data, index=_GLYCANS, columns=cols)


def test_get_biosynthetic_coherence_unpaired():
  df = _make_df()
  g1 = [c for c in df.columns if c.startswith("g1_")]
  g2 = [c for c in df.columns if c.startswith("g2_")]
  result, per_glycan = get_biosynthetic_coherence(df, g1, g2)
  assert list(result.index) == ["global_r2_weighted"]
  assert set(result.columns) == _EXPECTED_COLS
  assert -3.0 <= result.at[
      "global_r2_weighted", "group1_mean"] <= 1.0  # decoupled glycans score below zero instead of saturating there
  assert -3.0 <= result.at["global_r2_weighted", "group2_mean"] <= 1.0
  assert {"group1_r2", "group2_r2", "rewired", "top_changed_precursor"} <= set(per_glycan.columns)
  assert len(result.at["global_r2_weighted", "group1_scores"]) == len(g1)
  assert len(result.at["global_r2_weighted", "group2_scores"]) == len(g2)


def test_get_biosynthetic_coherence_paired():
  df = _make_df()
  g1 = [c for c in df.columns if c.startswith("g1_")]
  g2 = [c for c in df.columns if c.startswith("g2_")]
  result, per_glycan = get_biosynthetic_coherence(df, group1 = g1, group2 = g2, paired = True)
  assert list(result.index) == ["global_r2_weighted"]
  assert set(result.columns) == _EXPECTED_COLS
  assert per_glycan["p_val"].between(0, 1).all()
  # one glycan split over two rows (isomer peaks) is still one glycan with its whole abundance
  split = pd.concat([df.iloc[:2], df.iloc[[2]] / 2, df.iloc[[2]] / 2, df.iloc[3:]])
  pd.testing.assert_frame_equal(get_biosynthetic_coherence(split, group1 = g1, group2 = g2, n_permutations = 0)[0],
                                get_biosynthetic_coherence(df, group1 = g1, group2 = g2, n_permutations = 0)[0])


def test_get_biosynthetic_coherence_prebuilt_network_and_column_index(tmp_path):
  df = _make_df().reset_index()  # moves glycan strings into first column, index becomes integers
  g1 = [c for c in df.columns if c.startswith("g1_")]
  g2 = [c for c in df.columns if c.startswith("g2_")]
  net = construct_network(_GLYCANS)
  result, _ = get_biosynthetic_coherence(df, g1, g2, network = net)
  assert list(result.index) == ["global_r2_weighted"]
  assert set(result.columns) == _EXPECTED_COLS
  # A filepath is read like in every other analysis function; it failed with "'str' object has no attribute 'index'"
  df.to_csv(tmp_path / "coherence.csv", index = False)
  from_path, _ = get_biosynthetic_coherence(str(tmp_path / "coherence.csv"), group1 = g1, group2 = g2, network = net)
  pd.testing.assert_frame_equal(from_path, get_biosynthetic_coherence(pd.read_csv(tmp_path / "coherence.csv"), group1 = g1, group2 = g2, network = net)[0])  # pandas' CSV float parser is not round-trip exact, which can flip permutation ties


def test_get_biosynthetic_coherence_formula():
  df = glycomics_data_loader.human_skin_O_PMC5871710_BCC
  names = (df.group1.name, df.group2.name)
  old, old_glycans = get_biosynthetic_coherence(df, n_permutations = 50)
  new, new_glycans = get_biosynthetic_coherence(df, formula = '~ subject + group', contrast = ('group', names[1], names[0]), n_permutations = 50)
  pd.testing.assert_frame_equal(new, old)
  pd.testing.assert_frame_equal(new_glycans, old_glycans)
  meta = df.metadata.assign(batch = ['k', 'l', 'l', 'k'] * 10)
  res, per_glycan = get_biosynthetic_coherence(df, formula = '~ group + batch', contrast = ('group', names[1], names[0]), metadata = meta, n_permutations = 50)
  assert set(res.columns) == _EXPECTED_COLS and res[['p_val', 'shared_model_p_val', 'shared_model_p_val_permutation', 'null_sd']].notna().all(axis = None)
  assert (res.iloc[0].group1_name, res.iloc[0].group2_name) == names and np.isclose(res.iloc[0].group1_mean, np.mean(res.iloc[0].group1_scores))
  assert set(per_glycan.index) == set(old_glycans.index) and per_glycan.top_changed_precursor.notna().all()
  # an interaction sets the two diagonals of the cells against each other
  res = get_biosynthetic_coherence(df, formula = '~ group * batch', contrast = 'group:batch', metadata = meta, n_permutations = 0)[0].iloc[0]
  assert len(res.group1_scores) == len(res.group2_scores) == 20 and res.group1_name.count(',') == 1 and np.isfinite(res.p_val)
  with pytest.raises(ValueError, match = 'compares conditions'):
    get_biosynthetic_coherence(df, formula = '~ age + group', contrast = 'age', metadata = meta.assign(age = range(40)))
  with pytest.raises(ValueError, match = 'replaces group1'):
    get_biosynthetic_coherence(df, list(df.group1), list(df.group2), formula = '~ group')


@patch('glycowork.motif.draw.is_jupyter', return_value = True)
def test_infer_network(mock_jupyter):
    net = construct_network(["Gal(b1-4)GlcNAc(b1-3)Gal(b1-4)Glc-ol", "Gal(b1-4)Glc-ol"])
    spec_dic = {"test": construct_network(["GlcNAc(b1-3)Gal(b1-4)Glc-ol", "Gal(b1-4)Glc-ol"]), "org": net}
    net2 = infer_network(net, "org", ["test", "org"], spec_dic)
    assert nx.get_node_attributes(net2, "virtual")["GlcNAc(b1-3)Gal(b1-4)Glc-ol"] == 2
    plot = plot_network(net2, draw_glycans = False)


def test_export_network(tmp_path):
    net = construct_network(["Gal(b1-4)GlcNAc(b1-3)Gal(b1-4)Glc-ol", "Gal(b1-4)Glc-ol"])
    filepath = os.path.join(tmp_path, "test_network")
    export_network(net, filepath, other_node_attributes=["extra_attr"])
    net = construct_network(["Gal(b1-4)Glc-ol"])
    export_network(net, filepath, other_node_attributes=["extra_attr"])
    # Clean up
    os.remove(f"{filepath}_edge_list.csv")
    os.remove(f"{filepath}_node_labels.csv")


@pytest.fixture
def sample_objects():
    return {
        'obj1': [1, 2, 3, 4],
        'obj2': [2, 3, 4, 5],
        'obj3': [3, 4, 5, 6]
    }


@pytest.fixture
def sample_taxonomy_data():
    return pd.DataFrame({
        'glycan': [
            'Gal(b1-4)Glc-ol',
            'Gal(b1-4)GlcNAc(b1-3)Gal(b1-4)Glc-ol',
            'Fuc(a1-2)Gal(b1-4)Glc-ol',
            'Gal(b1-4)Glc-ol',
            'GalNAc(b1-3)Gal(b1-4)Glc-ol',
            'Neu5Ac(a2-3)Gal(b1-4)Glc-ol'
        ],
        'Species': ['Species1', 'Species1', 'Species1', 'Species2', 'Species2', 'Species2'],
        'Order': ['Order1', 'Order1', 'Order1', 'Order2', 'Order2', 'Order2'],
        'Class': ['Class1', 'Class1', 'Class1', 'Class2', 'Class2', 'Class2']
    }).set_index('glycan')


@pytest.fixture
def sample_networks():
    # Create network for Species1
    G1 = nx.DiGraph()
    G1.add_edge('Gal(b1-4)Glc-ol', 'GlcNAc(b1-3)Gal(b1-4)Glc-ol', diffs='GlcNAc(b1-3)')
    G1.add_edge('GlcNAc(b1-3)Gal(b1-4)Glc-ol', 'Gal(b1-4)GlcNAc(b1-3)Gal(b1-4)Glc-ol', diffs='Gal(b1-4)')
    G1.add_edge('Gal(b1-4)Glc-ol', 'Fuc(a1-2)Gal(b1-4)Glc-ol', diffs='Fuc(a1-2)')
    nx.set_node_attributes(G1, {node: {'virtual': 0} for node in G1.nodes()})
    # Create network for Species2
    G2 = nx.DiGraph()
    G2.add_edge('Gal(b1-4)Glc-ol', 'GalNAc(b1-3)Gal(b1-4)Glc-ol', diffs='GalNAc(b1-3)')
    G2.add_edge('Gal(b1-4)Glc-ol', 'Neu5Ac(a2-3)Gal(b1-4)Glc-ol', diffs='Neu5Ac(a2-3)')
    nx.set_node_attributes(G2, {node: {'virtual': 0} for node in G2.nodes()})
    return [G1, G2]


@pytest.fixture
def network_dict(sample_networks):
    return {
        'Species1': sample_networks[0],
        'Species2': sample_networks[1]
    }


@pytest.fixture
def sample_embeddings():
    return pd.DataFrame({
        'dim1': [0.1, 0.2, 0.3, 0.1, 0.2, 0.3],
        'dim2': [0.4, 0.5, 0.6, 0.4, 0.5, 0.6],
        'dim3': [0.7, 0.8, 0.9, 0.7, 0.8, 0.9]
    }, index=[
        'Gal(b1-4)Glc-ol',
        'Gal(b1-4)GlcNAc(b1-3)Gal(b1-4)Glc-ol',
        'Fuc(a1-2)Gal(b1-4)Glc-ol',
        'Gal(b1-4)Glc-ol',
        'GalNAc(b1-3)Gal(b1-4)Glc-ol',
        'Neu5Ac(a2-3)Gal(b1-4)Glc-ol'
    ])


def test_calculate_distance_matrix(sample_objects):
    # Test with dictionary input
    dm = calculate_distance_matrix(sample_objects, lambda x, y: abs(sum(x) - sum(y)))
    assert isinstance(dm, pd.DataFrame)
    assert list(dm.columns) == list(sample_objects.keys())
    assert dm.shape == (3, 3)
    assert (dm.values >= 0).all()
    assert (dm.values == dm.values.T).all()  # Symmetry
    assert np.all(np.diag(dm) == 0)  # Zero diagonal


def test_calculate_distance_matrix_with_list():
    # Test with list input
    objects = [[1, 2], [2, 3], [3, 4]]
    dm = calculate_distance_matrix(objects, lambda x, y: abs(sum(x) - sum(y)))
    assert isinstance(dm, pd.DataFrame)
    assert dm.shape == (3, 3)
    assert list(dm.columns) == [0, 1, 2]


def test_jaccard():
    list1 = [1, 2, 3]
    list2 = [2, 3, 4]
    distance = jaccard(list1, list2)
    assert isinstance(distance, float)
    assert 0 <= distance <= 1
    assert jaccard(list1, list1) == 0  # Identity
    # Test with networks
    G1 = nx.Graph([(1, 2), (2, 3)])
    G2 = nx.Graph([(2, 3), (3, 4)])
    net_distance = jaccard(G1.nodes(), G2.nodes())
    assert isinstance(net_distance, float)
    assert 0 <= net_distance <= 1


def test_distance_from_metric_by_name(sample_taxonomy_data, sample_networks):
    # A bare list can only be paired positionally, so passing a dict is what makes the labelling unambiguous
    named = dict(zip(dict.fromkeys(sample_taxonomy_data['Species']), sample_networks))
    dm = distance_from_metric(sample_taxonomy_data, named, cut_off = 1, rank = "Species")
    assert list(dm.columns) == list(named)
    assert jaccard([], []) == 0.0  # two empty networks are identical, not undefined


def test_distance_from_metric(sample_taxonomy_data, sample_networks, tmp_path):
    dm = distance_from_metric(
        sample_taxonomy_data,
        sample_networks,
        metric="Jaccard",
        cut_off=1,
        rank="Species"
    )
    assert isinstance(dm, pd.DataFrame)
    assert dm.shape[0] == dm.shape[1]  # Square matrix
    assert (dm.values >= 0).all()
    assert (dm.values == dm.values.T).all()  # Symmetry
    # Test invalid metric case
    try:
        dm_invalid = distance_from_metric(
            sample_taxonomy_data,
            sample_networks,
            metric="InvalidMetric",
            cut_off=1,
            rank="Species"
            )
        assert False, "Should have raised an exception for invalid metric"
    except ValueError:
        pass  # Expected behavior
    # Test dendrogram generation
    if dm is not None:
        # Test without file saving
        dendrogram_from_distance(dm, ylabel="Test")
        # Test with file saving
        dendrogram_from_distance(dm, ylabel="Test", filepath="test.png")
        dendrogram_from_distance(dm, filepath = tmp_path / "dendrogram.svg")  # a Path, as from pathlib, has no len() and no split()
        with patch('viscose.Figure.save', autospec = True) as mock_save:
            dendrogram_from_distance(dm, filepath = tmp_path / "dendrogram.png")
        assert mock_save.call_args[0][0].axes[0]._tick_opts['y']['glyphs'] == 'glycan'
        assert (tmp_path / "dendrogram.svg").read_text(encoding = "utf-8").lstrip().startswith("<?xml")


def test_distance_from_embeddings(sample_taxonomy_data, sample_embeddings):
    dm = distance_from_embeddings(
        sample_taxonomy_data,
        sample_embeddings,
        cut_off=1,
        rank="Species",
        averaging="median"
    )
    assert isinstance(dm, pd.DataFrame)
    assert dm.shape[0] == dm.shape[1]
    assert (dm.values >= 0).all()
    assert (dm.values == dm.values.T).all()
    # glycans_to_emb rows are numbered 0..n-1, which a filtered taxonomy frame does not share, so they pair up by position
    subset = sample_taxonomy_data.reset_index().set_axis(range(100, 106))
    positional = distance_from_embeddings(subset, sample_embeddings.reset_index(drop = True), cut_off = 1, rank = "Species", averaging = "median")
    pd.testing.assert_frame_equal(positional, dm)


def test_distance_from_embeddings_invalid_averaging(sample_taxonomy_data, sample_embeddings):
    with pytest.raises(ValueError):
        distance_from_embeddings(
            sample_taxonomy_data,
            sample_embeddings,
            averaging="invalid"
        )


def test_check_conservation():
    # Create sample data
    df = pd.DataFrame({
        'Species': ['Species1', 'Species1', 'Species2', 'Species2'],
        'Order': ['Order1', 'Order1', 'Order1', 'Order1'],
        'glycan': ['Gal(b1-4)Glc-ol'] * 4
    })
    # Create sample networks
    network_dic = {
        'Species1': nx.Graph([('Gal(b1-4)Glc-ol', 'GlcNAc(b1-3)Gal(b1-4)Glc-ol')]),
        'Species2': nx.Graph([('Gal(b1-4)Glc-ol', 'Fuc(a1-2)Gal(b1-4)Glc-ol')])
    }
    conservation = check_conservation(
        'Gal(b1-4)Glc-ol',
        df,
        network_dic,
        threshold=1
    )
    assert isinstance(conservation, dict)
    assert all(0 <= v <= 1 for v in conservation.values())
    # Test motif search
    conservation_motif = check_conservation(
        'Gal(b1-4)Glc',
        df,
        network_dic,
        threshold=1,
        motif=True
    )
    assert isinstance(conservation_motif, dict)
    assert all(0 <= v <= 1 for v in conservation_motif.values())
    conservation_motif = check_conservation(
        'Gal(b1-4)',
        df,
        network_dic,
        threshold=1,
        motif=True
    )
    assert isinstance(conservation_motif, dict)


def test_get_communities(sample_networks):
    communities = get_communities(sample_networks, ['net1', 'net2', 'net3'])
    assert isinstance(communities, dict)
    assert len(communities) > 0
    assert all(isinstance(v, list) for v in communities.values())
    assert all('_' in k for k in communities.keys())
    # Test without labels
    communities_no_labels = get_communities(sample_networks)
    assert isinstance(communities_no_labels, dict)
    assert len(communities_no_labels) > 0


def test_check_conservation_threshold():
    df = pd.DataFrame({
        'Species': ['Species1'] * 3,
        'Order': ['Order1'] * 3,
        'glycan': ['Gal(b1-4)Glc-ol'] * 3
    })
    network_dic = {
        'Species1': nx.Graph([('Gal(b1-4)Glc-ol', 'GlcNAc(b1-3)Gal(b1-4)Glc-ol')])
    }
    # Test with threshold higher than available glycans
    conservation = check_conservation(
        'Gal(b1-4)Glc-ol',
        df,
        network_dic,
        threshold=5
    )
    assert len(conservation) == 0


def test_get_communities_single_node():
    # Test with single-node networks
    single_node_networks = [nx.Graph([('A', 'A')]), nx.Graph([('B', 'B')])]
    communities = get_communities(single_node_networks)
    assert isinstance(communities, dict)
    assert len(communities) > 0
    assert all(isinstance(v, list) for v in communities.values())


@pytest.fixture
def sample_glycan_df():
    df = pd.DataFrame({
        'glycan': [
            'Gal(b1-4)Glc-ol',
            'Fuc(a1-3)[Gal(b1-4)]GlcNAc(b1-3)Gal(b1-4)Glc-ol',
            'Fuc(a1-2)Gal(b1-4)Glc-ol'
        ],
        'Species': [['Homo_sapiens'], ['Homo_sapiens'], ['Mus_musculus']],
        'Phylum': [['Chordata'], ['Chordata'], ['Chordata']],
        'tissue_sample': [['blood'], ['blood', 'liver'], ['brain']],
        'disease_association': [[], ['cancer'], []],
        'disease_direction': [[], ['up'], []],
        'disease_sample': [[], ['tumor'], []],
        'glytoucan_id': ['G00001', 'G00002', 'G00003']
    })
    # Add graph attribute for fast comparison
    df['graph'] = [glycan_to_nxGraph(g) for g in df['glycan']]
    return df


def test_check_presence_existing_glycan(sample_glycan_df, capsys):
    check_presence('Gal(b1-4)Glc-ol', sample_glycan_df)
    captured = capsys.readouterr()
    assert "Glycan already in dataset." in captured.out
    check_presence("WURCS=2.0/3,5,4/[a2122h-1b_1-5_2*NCC/3=O][a1122h-1b_1-5][a1122h-1a_1-5]/1-1-2-3-3/a4-b1_b4-c1_c3-d1_c6-e1", sample_glycan_df)


def test_check_presence_new_glycan(sample_glycan_df, capsys):
    check_presence('Neu5Ac(a2-3)Gal(b1-4)Glc-ol', sample_glycan_df)
    captured = capsys.readouterr()
    assert "It's your lucky day, this glycan is new!" in captured.out


def test_check_presence_with_species(sample_glycan_df, capsys):
    check_presence('Gal(b1-4)Glc-ol', sample_glycan_df, name='Mus_musculus')
    captured = capsys.readouterr()
    assert "It's your lucky day, this glycan is new!" in captured.out


def test_check_presence_invalid_species(sample_glycan_df, capsys):
    check_presence('Gal(b1-4)Glc-ol', sample_glycan_df, name='Invalid_species')
    captured = capsys.readouterr()
    assert "Invalid_species is not in dataset" in captured.out


def test_check_presence_fast_mode(sample_glycan_df, capsys):
    check_presence('Gal(b1-4)Glc-ol', sample_glycan_df, fast=True)
    captured = capsys.readouterr()
    assert "Glycan already in dataset." in captured.out
    with pytest.raises(KeyError):
        check_presence('Gal(b1-4)Glc-ol', sample_glycan_df, colname='not_a_column')
    with pytest.raises(KeyError):
        check_presence('Gal(b1-4)Glc-ol', sample_glycan_df, name='Homo sapiens', rank='not_a_column')


def test_read_glycoproteomics_fragpipe(tmp_path):
    for exp, inten in (('ctrl', '100'), ('case', '300')):
        (tmp_path / exp).mkdir()
        pd.DataFrame({'Spectrum': [f'{exp}_run.00001.00001.3', f'{exp}_run.00002.00002.3', f'{exp}_run.00003.00003.2', f'{exp}_run.00004.00004.2'],
                      'Spectrum File': [str(tmp_path / exp / 'interact.pep.xml')] * 4, 'Modified Peptide': ['EN[2319]GTVSR', 'EN[2319]GTVSR', 'EN[2465]GTVSR', 'PEPTIDEK'],
                      'Charge': ['3', '3', '2', '2'], 'Protein Start': ['102'] * 4, 'Intensity': [inten, inten, '50', '10'],
                      'Assigned Modifications': ['2N(2204.7724)', '2N(2204.7724)', '2N(2350.8303),5C(57.0215)', ''],
                      'Total Glycan Composition': ['HexNAc(4)Hex(5)NeuAc(2) % 2204.7724', 'HexNAc(4)Hex(5)NeuAc(2) % 2204.7724', 'HexNAc(4)Hex(5)Fuc(1)NeuAc(2) % 2350.8303', ''],
                      'Glycan q-value': ['0.0', '0.0', '0.5', ''], 'Is Decoy': ['false'] * 4, 'Protein ID': ['P19652'] * 4}).to_csv(tmp_path / exp / 'psm.tsv', sep = '\t', index = False)
    df = read_glycoproteomics(tmp_path / exp / 'psm.tsv' for exp in ('ctrl', 'case'))  # any iterable of files, e.g., from Path.glob
    assert isinstance(df, GlycoDataFrame)
    # repeated PSMs of one ion count once, the glycan FDR drops the fucosylated match, and the unglycosylated PSM is ignored
    assert df.to_dict('list') == {'ID': ['P19652_103_H5N4A2'], 'ctrl': [100.0], 'case': [300.0]}
    tmt = pd.read_csv(tmp_path / 'ctrl' / 'psm.tsv', sep = '\t', dtype = str).assign(**{'Mapped Proteins': '', 'Quan Usage': ['true', 'true', 'true', 'false'], '126': ['10', '20', '5', '7'],
                                                                                      'case_1': ['1', '2', '3', '4'], 'Apex Retention Time': ['30.1'] * 4})  # TMT: one column per channel after 'Quan Usage', named by the annotation file or by the channel
    tmt.to_csv(tmp_path / 'ctrl' / 'psm.tsv', sep = '\t', index = False)
    assert read_glycoproteomics(tmp_path / 'ctrl' / 'psm.tsv').to_dict('list') == {'ID': ['P19652_103_H5N4A2'], 'ctrl_126': [30.0], 'case_1': [3.0]}  # every PSM of a glycoform adds up, a bare channel gets its plex
    old = tmt.drop(columns = 'Total Glycan Composition')
    old.insert(0, 'Observed Modifications', ['HexNAc(4)Hex(5)NeuAc(2) % 2204.7724'] * 2 + ['HexNAc(4)Hex(5)Fuc(1)NeuAc(2) % 2350.8303', 'Mod1: Deamidation (PeakApex: 0.9838)'])  # older FragPipe wrote the glycan here, where other matches carry PTM-Shepherd's mass shifts
    old.insert(1, 'Glycan Score', ['4.6', '4.6', '1.2', ''])
    with warnings.catch_warnings():
        warnings.simplefilter('error')  # the mass shift of the unglycosylated match is no glycan without a site
        assert read_glycoproteomics(old).to_dict('list') == {'ID': ['P19652_103_H5N4A2'], 'ctrl_126': [30.0], 'case_1': [3.0]}


def test_read_glycoproteomics_pglyco_quant():
    df = pd.DataFrame({'RawName': ['S1', 'S1', 'S2'], 'Peptide': ['RRJMTQGR'] * 3, 'Mod': ['4,Oxidation[M];'] * 3, 'Charge': ['3'] * 3,
                       'GlycanComposition': ['H(4)N(4)F(1)', 'H(4)N(4)F(1)', 'H(5)N(2)'], 'Proteins': ['sp|P07998|RNAS1_HUMAN;sp|Q12860|CNTN1_HUMAN'] * 3, 'ProSites': ['62;494'] * 3,
                       'GlyDecoy': ['0'] * 3, 'PepDecoy': ['0', '0', '1'], 'TotalFDR': ['0.001'] * 3, 'Intensity(S1)': ['10', '10', '5'], 'Intensity(S2)': ['20', '20', '7']})
    assert read_glycoproteomics(df, sample_map = {'S1': 'ctrl', 'S2': 'ctrl'}).to_dict('list') == {'ID': ['P07998_62_H4N4F1'], 'ctrl': [30.0]}
    # decoy proteins are dropped even without a decoy column, contaminants keep their bare accession
    assert read_glycoproteomics(df.assign(Proteins = ['REV_sp|P07998|RNAS1_HUMAN', 'contam_sp|P07998|RNAS1_HUMAN', 'CON__P02768'], PepDecoy = '0')).to_dict('list') == {
        'ID': ['P02768_62_H5N2', 'P07998_62_H4N4F1'], 'S1': [5, 10], 'S2': [7, 20]}
    assert read_glycoproteomics(df.drop(columns = ['RawName', 'Intensity(S1)', 'Intensity(S2)'])).to_dict('list') == {'ID': ['P07998_62_H4N4F1'], 'sample1': [2.0]}  # a published table without its run column is one sample
    tmt = df.drop(columns = ['Intensity(S1)', 'Intensity(S2)']).assign(GlySpec = ['S1.105.105.3.1.dta', 'S1.212.212.3.1.dta', 'S2.98.98.2.1.dta'], **{'ReportIon (126.1277)': ['100', '50', '9'], 'ReportIon (127.1248)': ['200', '70', '9']})
    assert read_glycoproteomics(tmt).to_dict('list') == {'ID': ['P07998_62_H4N4F1'], '126.1277': [150.0], '127.1248': [270.0]}  # reporter ions of every PSM add up per channel


def test_read_glycoproteomics_byonic(tmp_path):
    pd.DataFrame({'Protein Name': ['>sp|P02763|A1AG1_HUMAN Alpha-1-acid glycoprotein 1', '>sp|P02763|A1AG1_HUMAN Alpha-1-acid glycoprotein 1', '>Reverse sp|P02763|A1AG1_HUMAN'],
                  'Peptide\n< ProteinMetrics Confidential >': ['K.N[+1216.42]ATN[+2204.77]GTK.E', 'K.QN[+203.08]QC[+57.021]FQS[+656.23]R.A', 'K.N[+1216.42]ATN[+2204.77]GTK.E'],
                  'Glycans\nNHFAGNa': ['HexNAc(2)Hex(5),HexNAc(4)Hex(5)NeuAc(2)', 'HexNAc(2)Hex(1)NeuAc(1)', 'HexNAc(2)Hex(5),HexNAc(4)Hex(5)NeuAc(2)'],
                  'Starting\nposition': [33, 70, 33], 'Comment': ['run1.ScanId;v=1;d1=1.1.3'] * 3}).to_excel(tmp_path / 'byonic.xlsx', sheet_name = 'Spectra', index = False)
    out = read_glycoproteomics(tmp_path / 'byonic.xlsx')
    assert out.set_index('ID')['run1'].to_dict() == {'P02763_33_H5N2': 1, 'P02763_36_H5N4A2': 1, 'P02763_71+76_H1N2A1': 1}


def test_read_glycoproteomics_psm_level(tmp_path):
    fragpipe = pd.DataFrame({'Spectrum': ['ctrl_run.00011.00011.3', 'ctrl_run.00012.00012.3'], 'Spectrum File': ['interact.pep.xml'] * 2, 'Peptide': ['ENGTVSR', 'ENGTVSR'],
                             'Modified Peptide': ['EN[2319]GTVSR', 'EN[2465]GTVSR'], 'Charge': ['3', '2'], 'Protein Start': ['102'] * 2, 'Assigned Modifications': ['2N(2204.7724)', '2N(2350.8303)'],
                             'Total Glycan Composition': ['HexNAc(4)Hex(5)NeuAc(2) % 2204.7724', 'HexNAc(4)Hex(5)Fuc(1)NeuAc(2) % 2350.8303'], 'Glycan q-value': ['0.0', '0.5'],
                             'Is Decoy': ['false'] * 2, 'Protein ID': ['P19652'] * 2})
    # one row per match that passed the filters, with its spectrum
    assert read_glycoproteomics(fragpipe, level = 'psm').to_dict('list') == {'run': ['ctrl_run'], 'scan': [11], 'peptide': ['ENGTVSR'], 'composition': ['H5N4A2'],
                                                                           'protein': ['P19652'], 'sites': ['103'], 'charge': [3]}
    pglyco = pd.DataFrame({'GlySpec': ['S1.105.105.3.1.dta'], 'RawName': ['S1'], 'Peptide': ['RRJMTQGR'], 'Charge': ['3'], 'GlycanComposition': ['H(4)N(4)F(1)'],
                           'Proteins': ['sp|P07998|RNAS1_HUMAN'], 'ProSites': ['62'], 'GlyDecoy': ['0'], 'PepDecoy': ['0'], 'TotalFDR': ['0.001']})
    assert read_glycoproteomics(pglyco, level = 'psm').iloc[0][['run', 'scan', 'peptide', 'composition', 'sites']].tolist() == ['S1', 105, 'RRNMTQGR', 'H4N4F1', '62']  # J is pGlyco's glycosylated Asn
    assert read_glycoproteomics(pglyco.assign(Scan = ['107']), level = 'psm')['scan'].tolist() == [107]  # a Scan column where pGlyco3 writes one
    byonic = pd.DataFrame({'Protein Name': ['>sp|P02763|A1AG1_HUMAN Alpha-1-acid glycoprotein 1'], 'Peptide\n< ProteinMetrics Confidential >': ['K.N[+1216.42]ATN[+2204.77]GTK.E'],
                           'Glycans\nNHFAGNa': ['HexNAc(2)Hex(5),HexNAc(4)Hex(5)NeuAc(2)'], 'Starting\nposition': [33], 'z': [3], 'Comment': ['run1.ScanId;v=1;d1=1.1.3'],
                           'Scan #': ['controllerType=0 controllerNumber=1 scan=33455']})
    byonic.to_excel(tmp_path / 'byonic.xlsx', sheet_name = 'Spectra', index = False)
    # two glycans add up to the match's total composition, their sites joined
    assert read_glycoproteomics(tmp_path / 'byonic.xlsx', level = 'psm').iloc[0].tolist() == ['run1', 33455, 'NATNGTK', 'H10N6A2', 'P02763', '33;36', 3]
    metamorpheus = pd.DataFrame({'File Name': [r'E:\data\frac3.mzML'], 'Scan Number': ['812'], 'Precursor Charge': ['4'], 'Protein Accession': ['P55095'], 'Base Sequence': ['HAEGTFTSDVSSYLEGQAAK'],
                                 'Start and End Residues In Protein': ['[98 to 117]'], 'Full Sequence': ['HAEGTFTSDVSS[O-linked glycosylation:H1N1A2 on X]YLEGQAAK'],
                                 'Plausible GlycanComposition': ['H1N1A2'], 'Decoy/Contaminant/Target': ['T'], 'QValue': ['0']})
    assert read_glycoproteomics(metamorpheus, level = 'psm').iloc[0].tolist() == ['frac3', 812, 'HAEGTFTSDVSSYLEGQAAK', 'H1N1A2', 'P55095', '109', 4]
    glycanfinder = pd.DataFrame({'Protein Accession': ['P02749|APOH_HUMAN'], 'Peptide': ['LGN(+2786.96)WSAMPSC(+57.02)K'], 'Glycan': ['(HexNAc)4(Hex)5(NeuAc)4'], 'Glycan Type': ['N-Link'],
                                 'Scan': ['F1:2210'], 'z': ['3'], 'Area C_3': ['10'], 'Sample Profile (Ratio)': ['1.00'], 'Start': ['251']})
    assert read_glycoproteomics(glycanfinder, level = 'psm')[['scan', 'peptide', 'composition', 'sites']].iloc[0].tolist() == [2210, 'LGNWSAMPSCK', 'H5N4A4', '253']
    fractions = pd.concat([glycanfinder, glycanfinder.assign(Scan = ['F2:2210'])])
    assert read_glycoproteomics(fractions, level = 'psm')[['run', 'scan']].values.tolist() == [['sample1:F1', 2210], ['sample1:F2', 2210]]  # one scan number in two fractions is two spectra
    glycresoft = pd.DataFrame({'glycopeptide': ['NEEYN(N-Glycosylation)K{Fuc:1; Hex:5; HexNAc:4; NeuAc:2}'], 'analysis': ['A'], 'q_value': ['0.001'], 'total_signal': ['1e6'],
                               'peptide_start': ['86'], 'protein_name': ['sp|P01857|IGHG1_HUMAN']})
    with pytest.raises(ValueError, match = 'names no spectra'):  # a table of glycopeptides has no spectra to compare
        read_glycoproteomics(glycresoft, level = 'psm')
    with pytest.raises(ValueError, match = 'No glycopeptide passed the filters'):  # every match fails the q-value filter
        read_glycoproteomics(fragpipe.assign(**{'Glycan q-value': ['0.5', '0.5']}), level = 'psm')
    with pytest.raises(ValueError, match = "level must be"):
        read_glycoproteomics(fragpipe, level = 'peptide')
    assert read_glycoproteomics(fragpipe).to_dict('list') == {'ID': ['P19652_103_H5N4A2'], 'ctrl_run': [1.0]}  # the glycoform table as before


def test_read_glycoproteomics_other_engines():
    glycresoft = pd.DataFrame({'glycopeptide': ['NEEYN(N-Glycosylation)K{Fuc:1; Hex:5; HexNAc:4; NeuAc:2}', 'N(N-Glycosylation)ITEIVYLTN(N-Glycosylation)TTIEK{Hex:10; HexNAc:8}'],
                               'analysis': ['A', 'A'], 'q_value': ['0.001', '0.0'], 'total_signal': ['1e6', '5e5'], 'peptide_start': ['86', '30'],
                               'protein_name': ['sp|P01857|IGHG1_HUMAN Immunoglobulin heavy constant gamma 1', 'sp|P02763|A1AG1_HUMAN']})
    assert read_glycoproteomics(glycresoft).set_index('ID')['A'].to_dict() == {'P01857_91_H5N4F1A2': 1e6, 'P02763_31+40_H10N8': 5e5}
    metamorpheus = pd.DataFrame({'File Name': [r'E:\data\frac3.mzML'], 'Protein Accession': ['A2AS86|P55095'], 'Start and End Residues In Protein': ['[98 to 117]'],
                                 'Full Sequence': ['HAEGTFTSDVSS[O-linked glycosylation:H1N1A2 on X]YLEGQAAK'], 'Plausible GlycanComposition': ['H1N1A2'], 'Decoy/Contaminant/Target': ['T'], 'QValue': ['0']})
    assert read_glycoproteomics(metamorpheus).to_dict('list') == {'ID': ['A2AS86_109_H1N1A2'], 'frac3': [1.0]}
    strucgp = pd.DataFrame({'FileName': ['run1'], 'ProteinID': ['P01857'], 'Glycosite_Position': ['180'], 'GlycanComposition': ['N4H5F1S1+Ammonium(+17)'], 'Peptide': ['EEQYNSTYR']})
    assert read_glycoproteomics(strucgp)['ID'].tolist() == ['P01857_180_H5N4F1A1']
    with pytest.warns(UserWarning, match = 'no protein or glycosylation site'):  # an empty protein cell is skipped, not read as the accession 'nan'
        assert read_glycoproteomics(pd.concat([strucgp, strucgp.assign(ProteinID = np.nan, GlycanComposition = 'N4H4F1')]))['ID'].tolist() == ['P01857_180_H5N4F1A1']
    coded = pd.DataFrame({'FileName': ['run1', 'run1'], 'ProteinID': ['P01857', 'P01857'], 'Glycosite_Position': ['180', '180'], 'GlycanComposition': ['N4H5F1S1+Ammonium(+17)', 'N4H4F1'],
                          'Peptide': ['EEQYNSTYR', 'EEQYNSTYR'], 'Structure_coding': ['A2B2C1D1E2F1G3gfedD1E2F1fedcbB5ba', None]})
    assert sorted(read_glycoproteomics(coded)['ID']) == ['P01857_180_H4N4F1', 'P01857_180_Neu5Ac(a2-3/6)Gal(b1-3/4)GlcNAc(b1-2)Man(a1-3)[Gal(b1-3/4)GlcNAc(b1-2)Man(a1-6)]Man(b1-4)GlcNAc(b1-4)[Fuc(a1-6)]GlcNAc']  # a structure code gives the full sequence, a row without one keeps its composition
    assert read_glycoproteomics(strucgp.drop(columns = 'FileName')).columns.tolist() == ['ID', 'sample1']  # published StrucGP tables drop the file column
    decipher = pd.DataFrame({'Site': ['O43866@226;O43866@229', 'P00738@211;P00739@153', 'O75882@1073'], 'Glycan': ['Hex(4)HexNAc(5)', 'Hex(5)HexNAc(4)NeuAc(2)', 'Hex(5)HexNAc(3)NeuAc(2)+225.06'],
                             'H_1': ['3.8e6', '2e6', '1e7'], 'H_2': ['', '1e6', '1e7']})
    with pytest.warns(UserWarning, match = 'unparseable'):
        out = read_glycoproteomics(decipher)
    assert out.set_index('ID').to_dict('index') == {'O43866_226/229_H4N5': {'H_1': 3.8e6, 'H_2': 0.0}, 'P00738_211_H5N4A2': {'H_1': 2e6, 'H_2': 1e6}}
    assert sorted(read_glycoproteomics(decipher.iloc[1:].assign(Glycan = ['Hex(5)HexNAc(4)NeuAc(2)+Na', 'Hex(5)HexNAc(4)NeuAc(2)Na(1)']))['ID']) == ['O75882_1073_H5N4A2', 'P00738_211_H5N4A2']  # an adduct is dropped, not read as a mass delta
    quant = pd.DataFrame({'Peptide': ['AALAAFNAQNNGSNFQLEEISR', 'AALAAFNAQNNGSNFQLEEISRK', 'AALAAFNAQNNGSNFQLEEISR'], 'Glycan': ['Hex(5)HexNAc(4)NeuAc(2)'] * 2 + ['Hex(4)HexNAc(4)NeuAc(1)+214.99'],
                          'GlycoSite': ['P02765@176;'] * 3, 'Area': ['3e6', '1e6', '5e5']})
    with pytest.warns(UserWarning, match = 'unparseable'):
        out = read_glycoproteomics([quant, quant.assign(Area = ['2e6', '0', '1e6'])], sample_map = {'sample1': 'HC_1', 'sample2': 'GC_1'})
    assert out.to_dict('list') == {'ID': ['P02765_176_H5N4A2'], 'HC_1': [4e6], 'GC_1': [2e6]}  # Glyco-Decipher's GlycoPeptideQuantificationArea.txt is one run, in which the peptides of a site add up
    with pytest.raises(ValueError, match = 'not a recognized'):  # 'GlycoSite', 'Glycan', and 'Area' without a Glyco-Decipher site such as 'P02765@176'
        read_glycoproteomics(pd.DataFrame({'Peptide': ['EEQYNSTYR'], 'Glycan': ['H5N4F1'], 'GlycoSite': ['180'], 'Area': ['1.0']}))
    glycanfinder = pd.DataFrame({'Protein Accession': ['P02749|APOH_HUMAN'], 'Peptide': ['LGN(+2786.96)WSAMPS(+755.30)C(+57.02)K'], 'Glycan': ['(HexNAc)4(Hex)5(NeuAc)4;(HexNAc)3(Fuc)1'],
                                 'Glycan Type': ['N-Link;O-Link'], 'Area C_3': ['10'], 'Area H_1': ['20'], 'Sample Profile (Ratio)': ['1.00:2.00'], 'Area C': ['10'], 'Start': ['251']})
    assert read_glycoproteomics(glycanfinder).set_index('ID').to_dict('index') == {'P02749_253_H5N4A4': {'C_3': 10.0, 'H_1': 20.0}, 'P02749_259_N3F1': {'C_3': 10.0, 'H_1': 20.0}}
    with pytest.raises(ValueError, match = 'not a recognized'):
        read_glycoproteomics(pd.DataFrame({'glycan': ['Gal(b1-4)Glc']}))
    with pytest.raises(ValueError, match = 'not a recognized'):  # 'Site' and 'Glycan' columns alone are no Glyco-Decipher site table, whose sites are 'P00738@211'
        read_glycoproteomics(pd.DataFrame({'Protein': ['P01857'], 'Site': ['180'], 'Glycan': ['H5N4F1'], 'S1': ['1.0']}))
    with pytest.raises(ValueError, match = 'not a recognized'):  # nor are 'Protein Name', 'Position', and 'Composition' without a Byonic peptide column
        read_glycoproteomics(pd.DataFrame({'Protein Name': ['P01857'], 'Position': ['180'], 'Composition': ['H5N4F1'], 'S1': ['1.0']}))
    byologic = pd.DataFrame({'Row#': ['70', '70.1', '70.2', '71'], 'Protein Name': ['>sp|P01857|IGHG1_HUMAN'] * 4, 'Sequence': ['EEQYNSTYR'] * 3 + ['TKPREEQYNSTYR'],
                             'Glycans': ['HexNAc(4)Hex(5)Fuc(1)'] * 4, 'Start AA': ['176', '176', '176', '172'], 'Mod. Summary': ['N5(NGlycan / 1444.53)'] * 3 + ['N9(NGlycan / 1444.53)'],
                             'XIC area summed': ['30', '10', '20', '5'], 'MS Alias name': ['A; B', 'A', 'B', 'A'], 'z': ['2', '2', '2', '3']})
    assert read_glycoproteomics(byologic).to_dict('list') == {'ID': ['P01857_180_H5N4F1'], 'A': [15.0], 'B': [20.0]}  # per-sample rows (70.1, 70.2) replace their all-sample parent, a peptide seen once (71) only has the parent
    glycresoft.loc[1, 'peptide_start'] = np.nan
    with pytest.warns(UserWarning, match = 'no protein or glycosylation site'):
        assert read_glycoproteomics(glycresoft)['ID'].tolist() == ['P01857_91_H5N4F1A2']
    with pytest.raises(ValueError, match = 'No glycopeptide passed'), pytest.warns(UserWarning):
        read_glycoproteomics(glycresoft, max_q = 1e-4)


def test_canonicalize_composition_glycomics_formats():
    assert canonicalize_composition('(dHex)1 (Hex)5 (NeuAc)2 (HexNAc)4 ', as_string = True) == 'H5N4F1A2'
    assert canonicalize_composition('Hex5HexNAc2Phosphate1') == {'Hex': 5, 'HexNAc': 2, 'P': 1}
    assert canonicalize_composition('Hex4HexNAc2Sulphate1') == canonicalize_composition('Hex4HexNAc2Sulfate1') == {'Hex': 4, 'HexNAc': 2, 'S': 1}
    assert canonicalize_composition('Hex(6)HexNAc(4)NeuAc[+13.0316](2)', as_string = True) == 'H6N4L2'  # a methylamide (SALSA) is a2-3
    assert canonicalize_composition('Hex(5)HexNAc(4)NeuAc[+80.0787](1)NeuAc[+75.0473](1)', as_string = True) == 'H5N4E1L1'  # glycoqueuing's d5-anilide is a2-6, its d0-anilide a2-3 (GQ, d0 on both, names no linkage)
    assert canonicalize_composition('Hex(5)HexNAc(4)NeuAc[+41.0629](1)NeuAc[-0.9840](1)NeuAc[+16.0500](1)', as_string = True) == 'H5N4A1E1L1'  # isopropylamide, amide, an unknown shift
    assert canonicalize_composition('{Fuc^Me:1; Hex^Me:6; HexNAc^Me:5}$C1H4', as_string = True) == 'H6N5F1'
    # linkage-specific sialic acid derivatives keep the linkage they tell, as E (a2-6) and L (lactone-forming a2-3/8/9), and read back
    assert canonicalize_composition('H5N4F1E1L1', as_string = True) == 'H5N4F1E1L1'
    assert canonicalize_composition('H5N4F1E1L1') == {'Hex': 5, 'HexNAc': 4, 'dHex': 1, 'Neu5Ac_a2-6': 1, 'Neu5Ac_a2-3': 1}
    assert canonicalize_composition('H5N4AmG1EG1', as_string = True) == 'H5N4Ge1Gl1' == canonicalize_composition('H5N4Ge1Gl1', as_string = True)
    assert canonicalize_composition('HexNAc4Hex5eNeuAc1lNeuAc1', as_string = True) == canonicalize_composition('H5N4M1Am1', as_string = True) == 'H5N4E1L1'
    assert canonicalize_composition({'Kdn_a2-6': 1, 'Hex': 1}, as_string = True) == 'H1KdnE1' and canonicalize_composition('H1KdnE1') == {'Hex': 1, 'Kdn_a2-6': 1}
    assert is_composition('H5N4F1E1L1') and is_composition('H5N4Ge1Gl1')
    assert is_composition('(Hex)5 (HexNAc)2') and is_composition('Hex(6)HexNAc(4)NeuAc[+13.0316](2)')
    assert not is_composition('(Hex)3 (HexNAc)1 (NeuAc)1 + (Man)3(GlcNAc)2')
    # adducts written into a composition are no residues: MSFragger-Glyco's Na(1) and NH4(1), StrucGP's '+Ammonium(+17)', and ion notation
    assert canonicalize_composition('HexNAc(4)Hex(5)NeuAc(1)Na(1)', as_string = True, strict = True) == 'H5N4A1'
    assert {canonicalize_composition(c, as_string = True) for c in ['HexNAc(4)Hex(5)Fuc(1)NH4(1)', '(Hex)5 (HexNAc)4 (dHex)1 (NH4)1', '{Hex:5; HexNAc:4; Fuc:1; Na:1}', 'N4H5F1+Ammonium(+17)', 'H5N4F1+2Na', 'H5N4F1 [M+Na]+']} == {'H5N4F1'}
    assert is_composition('H5N4F1 [M+Na]+') and is_composition('HexNAc(4)Hex(5)NH4(1)')
    assert canonicalize_composition('H5N4K1', as_string = True) == 'H5N4K1'  # a bare K is left alone, only '+K' is potassium
    assert canonicalize_iupac('FA2G2S1 [M+Na]+') == canonicalize_iupac('FA2G2S1')
    # ...and written back in search engine glycan database formats, which canonicalize_composition reads again
    assert canonicalize_composition('H5N4F1A2', as_string = True, string_format = 'byonic') == 'HexNAc(4)Hex(5)Fuc(1)NeuAc(2)'
    assert canonicalize_composition({'Hex': 5, 'HexNAc': 4, 'Neu5Gc': 1, 'S': 1}, as_string = True, string_format = 'glycresoft') == '{Hex:5; HexNAc:4; Neu5Gc:1; @sulfate:1}'
    for comp in ['H5N4F1A2', 'H3N2X1F1', 'H5N4G1S1P1', 'H3N2HexA1Kdn1']:
        for string_format in ['byonic', 'glycresoft']:
            assert canonicalize_composition(canonicalize_composition(comp, as_string = True, string_format = string_format), as_string = True) == canonicalize_composition(comp, as_string = True)
    assert canonicalize_composition('H5N4F1A2', string_format = 'byonic') == {'Hex': 5, 'HexNAc': 4, 'dHex': 1, 'Neu5Ac': 2}  # string_format only matters with as_string
    with pytest.raises(ValueError):
        canonicalize_composition('H5N4F1A2', as_string = True, string_format = 'pglyco')
    with pytest.raises(ValueError):
        canonicalize_composition({'Neu5Ac': 1, 'Ac': 1}, as_string = True, string_format = 'byonic')  # Byonic has no O-acetyl


def test_read_glycomics_skyline():
    long = pd.DataFrame({'Molecule List Name': ['O-glycans'] * 6, 'Molecule Name': ['H1N1S1', 'H1N1S1', 'H1N1S1', 'H1N1S1', '(Hex)1 (HexNAc)1 ', 'Man5'],
                         'Molecule Note': ['24.1', '24.1', '25.4', '25.4', '', ''], 'Precursor Charge': ['1'] * 6,
                         'Replicate Name': ['ctrl', 'case', 'ctrl', 'case', 'ctrl', 'ctrl'], 'Total Area MS1': ['100', '50', '20', '#N/A', '*1.5E+2', '7']})
    out = read_glycomics(long)
    assert out.columns.tolist() == ['glycan', 'ctrl', 'case']
    # S is NeuAc in Skyline names, isomers of one composition add up, and Man5 is a sequence
    assert out.set_index('glycan').to_dict('index') == {'H1N1A1': {'ctrl': 120.0, 'case': 50.0}, 'H1N1': {'ctrl': 150.0, 'case': 0.0}, canonicalize_iupac('Man5'): {'ctrl': 7.0, 'case': 0.0}}
    wide = pd.DataFrame({'Protein Name': ['AB', 'AB'], 'Peptide': ['H1N1S1', 'H1N1S1'], 'Molecule Note': ['24.1-HexNAc', '25.4-HexNAc'], 'Precursor Charge': ['1', '1'],
                         '01_Ogly Total Area MS1': ['172056016', '43020300'], '01_Ogly Normalized Area': ['1.7E+8', '4.3E+7'], '02_Ogly Total Area MS1': ['1', '#N/A']})
    assert read_glycomics(wide).to_dict('list') == {'glycan': ['H1N1A1'], '01_Ogly': [215076316.0], '02_Ogly': [1.0]}
    # replicates whose Sample Type marks them as no study sample (blank, QC, standard) are left out, with a warning
    typed = long.assign(**{'Sample Type': ['Unknown', 'Quality Control', 'Unknown', 'Quality Control', 'Unknown', 'Unknown']})
    with pytest.warns(UserWarning, match = "1 Skyline replicates marked as blank"):
        assert read_glycomics(typed).columns.tolist() == ['glycan', 'ctrl']


def test_read_glycomics_summary_files(tmp_path):
    (tmp_path / 'lacy_Summary.txt').write_text('Parameter Settings\t\t\nLaCyTools Version\t2.0.1\t\n\t\t\nAbsolute Intensity (Background Subtracted, 2+)\tH5N4F1S1\tIgGI1H5N4\t\nFraction\t0.93\t0.92\t\n'
                                               'Exact mass of most abundant isotopologue\t[1203.97]\t[1284.99]\t\nS1.raw\t100\t10\t\nS2.raw\t50\t\t\n\t\t\t\nAbsolute Intensity (Background Subtracted, 3+)\tH5N4F1S1\tIgGI1H5N4\t\n'
                                               'Fraction\t0.93\t0.92\t\nExact mass of most abundant isotopologue\t[802.98]\t[857.00]\t\nS1.raw\t20\t5\t\nS2.raw\t10\t\t\n\t\t\t\nNoise (2+)\tH5N4F1S1\tIgGI1H5N4\t\nS1.raw\t999\t999\t\n')
    out = read_glycomics(tmp_path / 'lacy_Summary.txt')
    assert out.set_index('glycan').round(3).to_dict('index') == {'H5N4F1A1': {'S1.raw': 129.032, 'S2.raw': 64.516}, 'IgGI_1_H5N4': {'S1.raw': 16.304, 'S2.raw': 0.0}}  # divided by the integrated share of the isotope envelope (Fraction), as GlycoDash does; IgGI1H5N4 is the H5N4 glycopeptide of the IgGI peptide block
    qc_block = lambda z, a, b: f'S/N ({z}+)\tH5N4F1S1\tIgGI1H5N4\t\nFraction\t0.93\t0.92\t\nExact mass of most abundant isotopologue\t[1]\t[2]\t\nS1.raw\t50\t{a}\t\nS2.raw\t40\t{b}\t\n\t\t\t\n'
    (tmp_path / 'lacy_qc_Summary.txt').write_text((tmp_path / 'lacy_Summary.txt').read_text() + '\n' + qc_block(2, 3, 2) + qc_block(3, 30, 20))
    with pytest.warns(UserWarning, match = 'passed qc in fewer than'):  # IgGI1H5N4 2+ is noise (S/N 3 and 2), its 3+ passes
        out = read_glycomics(tmp_path / 'lacy_qc_Summary.txt')
    assert out.set_index('glycan').round(3).to_dict('index') == {'H5N4F1A1': {'S1.raw': 129.032, 'S2.raw': 64.516}, 'IgGI_1_H5N4': {'S1.raw': 5.435, 'S2.raw': 0.0}}
    assert read_glycomics(tmp_path / 'lacy_qc_Summary.txt', qc = {}).set_index('glycan').round(3).loc['IgGI_1_H5N4', 'S1.raw'] == 16.304
    (tmp_path / 'massy_Summary.txt').write_text('Processing Parameters\nCharge carrier\t[M+Na]+\n\nAnalyte Area - Background Area\tCalibrated\tH5N4F1E1\tH5N4F1L1\tH3N4F1\n\t[M+Na]+\t2000.7\t1950.6\t1485.5\n'
                                                'S1.xy\t1\t100.0\t50.0\t10.0\nS2.xy\t1\t80.0\t40.0\t0.0\n\nS/N\tCalibrated\tH5N4F1E1\tH5N4F1L1\tH3N4F1\n\t[M+Na]+\t2000.7\t1950.6\t1485.5\nS1.xy\t1\t9\t9\t9\n')
    out = read_glycomics(tmp_path / 'massy_Summary.txt', sample_map = lambda s: s.split('.')[0])  # the ethyl ester (a2-6) and the lactone (a2-3) stay apart
    assert out.set_index('glycan').to_dict('index') == {'H3N4F1': {'S1': 10.0, 'S2': 0.0}, 'H5N4F1E1': {'S1': 100.0, 'S2': 80.0}, 'H5N4F1L1': {'S1': 50.0, 'S2': 40.0}}
    # MassyTools 2 writes '<analyte> [<z>z]' headers and an 'Exact m/z' row; charge states of one analyte add up, negative background-subtracted areas are no signal
    (tmp_path / '2026-10-14 1200_summary.txt').write_text('MassyTools Metadata\nVersion:\t2.0.0\n\nBackground Subtracted Intensities (Area)\tH5N4F1E1 [1z]\tH5N4F1E1 [2z]\tH3N4F1 [1z]\nExact m/z\t2000.7\t1000.9\t1485.5\n'
                                                          'S1\t100.0\t20.0\t10.0\nS2\t80.0\t0.0\t-3.0\n\nMass Accuracy [ppm]\tH5N4F1E1 [1z]\tH5N4F1E1 [2z]\tH3N4F1 [1z]\nExact m/z\t2000.7\t1000.9\t1485.5\nS1\t1.2\t0.4\t3.0\n\n')
    for out in (read_glycomics(tmp_path / '2026-10-14 1200_summary.txt'), read_abundances(tmp_path / '2026-10-14 1200_summary.txt')):
        assert out.set_index('glycan').to_dict('index') == {'H3N4F1': {'S1': 10.0, 'S2': 0.0}, 'H5N4F1E1': {'S1': 120.0, 'S2': 80.0}}


def test_read_glycomics_tables(tmp_path):
    glyhunter = pd.DataFrame({'glycan': ['Hex(5)HexNAc(4)NeuAc[+13.0316](1)', 'Hex(5)HexNAc(4)NeuAc[+16.0500](1)', 'Hex(3)HexNAc(3)dHex(1)'], 'N21': ['10', '20', '5'], 'N22': ['1', '', '7']})
    # GlyHunter's methylamide (SALSA) is an a2-3 sialic acid, a shift no linkage-specific derivative has a plain one
    assert read_glycomics(glyhunter).set_index('glycan').to_dict('index') == {'H3N3F1': {'N21': 5.0, 'N22': 7.0}, 'H5N4L1': {'N21': 10.0, 'N22': 1.0}, 'H5N4A1': {'N21': 20.0, 'N22': 0.0}}
    (tmp_path / 'run_glycan_abundance_table.csv').write_text('Sample,ctrl_1,ctrl_2,case_1\nGroup,ctrl,ctrl,case\nH5N4S1F1_12.34,100.0,90.0,10.0\nH5N4S1F1_14.20,10.0,9.0,30.0\n')
    gg = read_glycomics(tmp_path / 'run_glycan_abundance_table.csv')
    assert gg.to_dict('list') == {'glycan': ['H5N4F1A1'], 'ctrl_1': [110.0], 'ctrl_2': [99.0], 'case_1': [40.0]}
    assert gg.group1 == ['ctrl_1', 'ctrl_2'] and gg.group2 == ['case_1']
    pd.DataFrame({'composition': ['{Hex:5; HexNAc:4; Neu5Ac:2}', '{Fuc^Me:1; Hex^Me:5; HexNAc^Me:4}$C1H4', 'None'], 'neutral_mass': ['2222.78', '2500.0', '1000.0'], 'score': ['20', '15', '5'],
                  'total_signal': ['1e7', '3e6', '5e5']}).to_csv(tmp_path / 'serum_A.csv', index = False)
    assert read_glycomics(tmp_path / 'serum_A.csv').set_index('glycan')['serum_A'].to_dict() == {'H5N4A2': 1e7, 'H5N4F1': 3e6}
    candy = pd.DataFrame({'top1_pred': ['Gal(b1-3)GalNAc', None], 'composition': [{'Hex': 1, 'HexNAc': 1}, {'Hex': 2, 'HexNAc': 2}], 'num_spectra': [3, 1], 'rel_abundance': [90.0, 10.0]},
                         index = pd.Index([384.15, 749.3], name = 'm/z'))
    assert read_glycomics(candy).set_index('glycan')['sample1'].to_dict() == {'Gal(b1-3)GalNAc': 90.0, 'H2N2': 10.0}
    with pytest.warns(UserWarning, match = 'adducts'):
        assert read_glycomics(pd.DataFrame({'glycan': ['H5N4F1A1', 'H5N4F1A1+Na', 'HexNAc(4)Hex(5)Fuc(1)NeuAc(1)Na(1)'], 'S1': ['10', '2', '1']})).to_dict('list') == {'glycan': ['H5N4F1A1'], 'S1': [13.0]}
    with pytest.raises(ValueError, match = 'No abundances'):
        read_glycomics(pd.DataFrame({'glycan': ['Gal(b1-4)Glc'], 'note': ['x']}))
    with pytest.raises(ValueError, match = 'reset_index'):  # glycans in the index
        read_glycomics(pd.DataFrame({'S1': [1.0]}, index = ['Gal(b1-4)Glc']))


def test_read_glycomics_glycoworkbench_and_compound_discoverer(tmp_path):
    m3 = 'freeEnd--?b1D-GlcNAc,p--4b1D-GlcNAc,p--4b1D-Man,p(--3a1D-Man,p)--6a1D-Man,p$MONO,perMe,Na,0,freeEnd'
    m4 = 'freeEnd--?b1D-GlcNAc,p--4b1D-GlcNAc,p--4b1D-Man,p(--3a1D-Man,p--2a1D-Man,p)--6a1D-Man,p$MONO,perMe,Na,0,freeEnd'
    ann = lambda mz, i, frag: f'<PeakAnnotation><Peak mz_ratio="{mz}" intensity="{i}"/><Annotation ions="Na" neutralExchanges="0"><FragmentEntry fragment="{frag}" name="" mass="0.0" mz_ratio="0.0" score="0.0"/></Annotation></PeakAnnotation>'
    scan = lambda name, peaks, msms = 'false': (f'<Scan name="{name}" is_msms="{msms}"><PeakList/><AnnotatedPeakList><Annotations><Glycan structure="{m3}"/><PeakAnnotationCollection>'
                                               + ''.join(ann(*p) for p in peaks) + '</PeakAnnotationCollection></Annotations></AnnotatedPeakList></Scan>')
    (tmp_path / 'profile.gwp').write_text('<GlycanWorkspace><Configuration/>' + scan('ctrl', [(1171.6, 100, m3), (1375.7, 40, m4), (1375.7, 40, m4), (900.0, 50, '')])
                                          + scan('case', [(1171.6, 30, m3), (597.3, 70, m3.replace('--6a1D-Man,p', '--6a1D-Man,p/#bcleavage'))]) + scan('msms', [(1171.6, 9, m3)], msms = 'true') + '</GlycanWorkspace>')
    # one abundance per peak and structure, fragments and MS/MS scans skipped, peaks without a structure ignored
    assert read_glycomics(tmp_path / 'profile.gwp').set_index('glycan').to_dict('index') == {canonicalize_iupac(m3): {'ctrl': 100.0, 'case': 30.0}, canonicalize_iupac(m4): {'ctrl': 40.0, 'case': 0.0}}
    cd = pd.DataFrame({'Name': ['HexNAc(4)Hex(5)NeuAc(2)', 'Man5', None], 'Formula': ['C84 H138 N6 O62', 'C46 H78 N2 O36', 'C6 H12 O6'], 'Calc. MW': ['2222.78', '1234.43', '180.06'],
                       'Area: S1.raw (F1)': ['100', '50', '9'], 'Area: S2.raw (F2)': ['80', '', '9'], 'Norm. Area: S1.raw (F1)': ['1', '1', '1']})
    assert read_glycomics(cd).set_index('glycan').to_dict('index') == {'H5N4A2': {'S1': 100.0, 'S2': 80.0}, canonicalize_iupac('Man5'): {'S1': 50.0, 'S2': 0.0}}


def test_read_abundances(tmp_path):
    plain = pd.DataFrame({'glycan': ['Gal(b1-4)Glc', 'Gal(b1-4)Glc', 'Fuc(a1-2)Gal(b1-4)Glc'], 'S1': [1.0, 2.0, 3.0], 'S2': [4.0, 5.0, 6.0], 'note': ['a', 'b', 'c']})
    plain.to_csv(tmp_path / 'plain.csv', index = False)
    pd.testing.assert_frame_equal(read_abundances(tmp_path / 'plain.csv'), pd.read_csv(tmp_path / 'plain.csv'))  # a glycowork table is read exactly as written
    pd.DataFrame({'Protein': ['P01857'], 'Site': [180], 'Glycan': ['H5N4F1'], 'S1': [1.0]}).to_csv(tmp_path / 'own.csv', index = False)
    pd.testing.assert_frame_equal(read_abundances(tmp_path / 'own.csv'), pd.read_csv(tmp_path / 'own.csv'))  # not mistaken for a Glyco-Decipher site table
    pd.DataFrame({'Molecule Name': ['H5N4F1S1', 'H5N4F1S1'], 'Replicate Name': ['ctrl', 'case'], 'Total Area MS1': ['10', '20']}).to_csv(tmp_path / 'skyline.csv', index = False)
    assert read_abundances(tmp_path / 'skyline.csv').to_dict('list') == {'glycan': ['H5N4F1A1'], 'ctrl': [10.0], 'case': [20.0]}
    with pd.ExcelWriter(tmp_path / 'skyline.xlsx') as w:
        pd.DataFrame({'Exported by': ['Skyline']}).to_excel(w, sheet_name = 'Info', index = False)
        pd.read_csv(tmp_path / 'skyline.csv').to_excel(w, sheet_name = 'Report', index = False)
    assert read_abundances(tmp_path / 'skyline.xlsx').to_dict('list') == {'glycan': ['H5N4F1A1'], 'ctrl': [10], 'case': [20]}  # the report on the second sheet
    (tmp_path / 'skyline_de.csv').write_bytes('Molecule Name;Replicate Name;Total Area MS1\nH5N4F1S1;Müller;1,5E+07\nH5N4F1S1;case;2,25\n'.encode('cp1252'))
    assert read_abundances(tmp_path / 'skyline_de.csv').to_dict('list') == {'glycan': ['H5N4F1A1'], 'Müller': [1.5e7], 'case': [2.25]}  # German Excel or Skyline: semicolons, decimal commas, Windows code page
    (tmp_path / 'plain_de.csv').write_text('glycan;S1;S2\nGal(b1-4)Glc;1,5;2\n')
    assert read_abundances(tmp_path / 'plain_de.csv').to_dict('list') == {'glycan': ['Gal(b1-4)Glc'], 'S1': [1.5], 'S2': [2]}
    with pd.ExcelWriter(tmp_path / 'supplement.xlsx') as w:  # a published supplementary table: title and caption rows, a blank row, and a group row with merged cells above the header
        pd.DataFrame([['Table S2. N-glycans'] + [None] * 4, ['Values in % of total'] + [None] * 4, [None] * 5, [None, 'ctrl', None, 'case', None], ['glycan', 'S1', 'S2', 'S3', 'S4'],
                      ['Gal(b1-4)Glc', 1.5, 2.0, 3.0, 4.0]]).to_excel(w, index = False, header = False)
    assert read_abundances(tmp_path / 'supplement.xlsx').to_dict('list') == {'glycan': ['Gal(b1-4)Glc'], 'S1': [1.5], 'S2': [2.0], 'S3': [3.0], 'S4': [4.0]}
    (tmp_path / 'supplement.csv').write_text('"Table S1. Glycans, quantified",,\n,,\nglycan,S1,S2\nGal(b1-4)Glc,1.5,2\n')  # Excel pads every row of its CSV export with separators
    assert read_abundances(tmp_path / 'supplement.csv').to_dict('list') == {'glycan': ['Gal(b1-4)Glc'], 'S1': [1.5], 'S2': [2]}
    rng = np.random.default_rng(0)
    rows = [{'RawName': 'S1', 'Peptide': pep, 'Mod': '', 'Charge': '3', 'GlycanComposition': g, 'Proteins': prot, 'ProSites': site, 'TotalFDR': '0.001',
             **{f'Intensity(S{i})': str(round(rng.uniform(50, 150) * (3 if i > 3 and g == 'H(5)N(4)A(2)' else 1), 2)) for i in range(1, 7)}}
            for pep, prot, site in (('EJGTR', 'sp|P19652|A1AG2_HUMAN', '103'), ('JITR', 'sp|P02763|A1AG1_HUMAN', '33')) for g in ('H(5)N(4)A(2)', 'H(5)N(4)A(1)', 'H(5)N(4)F(1)A(2)', 'H(6)N(5)A(3)')]
    pd.DataFrame(rows).to_csv(tmp_path / 'pglycoquant.list', sep = '\t', index = False)
    gp = read_abundances(tmp_path / 'pglycoquant.list')
    (tmp_path / 'pglycoquant_supplement.list').write_text('Table S5. N-glycopeptides quantified by pGlycoQuant\n\n' + (tmp_path / 'pglycoquant.list').read_text())
    pd.testing.assert_frame_equal(read_abundances(tmp_path / 'pglycoquant_supplement.list'), gp)  # the engine is recognized below a title
    assert gp['ID'].str.startswith(('P19652_103_', 'P02763_33_')).all()
    res = get_differential_expression(tmp_path / 'pglycoquant.list', group1 = ['S1', 'S2', 'S3'], group2 = ['S4', 'S5', 'S6'])
    assert 'Glycosite' in res.columns  # the per-glycosite analysis switched on by itself
    abund = pd.DataFrame({'glycan': ['Gal(b1-4)Glc', 'Fuc(a1-2)Gal(b1-4)Glc', 'Neu5Ac(a2-3)Gal(b1-4)Glc'],
                          **{f'S{i}': rng.uniform(1, 10, 3) for i in range(1, 7)}})
    abund.to_csv(tmp_path / 'abund.csv', index = False)
    g1, g2 = ['S1', 'S2', 'S3'], ['S4', 'S5', 'S6']
    assert np.allclose(get_distance_matrix(tmp_path / 'abund.csv').values, get_distance_matrix(abund).values)
    assert np.allclose(get_pcoa(tmp_path / 'abund.csv', groups = [1, 1, 1, 2, 2, 2], permutations = 9, random_state = 0).values, get_pcoa(abund, groups = [1, 1, 1, 2, 2, 2], permutations = 9, random_state = 0).values)
    pd.testing.assert_frame_equal(get_biodiversity(tmp_path / 'abund.csv', group1 = g1, group2 = g2, metrics = ['alpha'])[0], get_biodiversity(abund, group1 = g1, group2 = g2, metrics = ['alpha'])[0])
    assert get_roc(tmp_path / 'abund.csv', group1 = g1, group2 = g2, random_state = 0) == get_roc(abund, group1 = g1, group2 = g2, random_state = 0)


def test_read_abundances_dataset_names():
    cached = glycomics_data_loader.human_serum_bacteremia_N_PMID33535571
    for name in ('human_serum_bacteremia_N_PMID33535571', 'glycomics_human_serum_bacteremia_N_PMID33535571.csv'):
        df = read_abundances(name)
        assert isinstance(df, GlycoDataFrame) and df.shape == cached.shape
        assert list(df.group1) == list(cached.group1)  # contrasts come along
    df.iloc[0, 1] = -1.0
    assert cached.iloc[0, 1] != -1.0  # a copy, never the cached loader frame
    assert read_abundances(
        'human_milk_N_PMID34087070').shape == glycoproteomics_data_loader.human_milk_N_PMID34087070.shape
    with pytest.raises(FileNotFoundError):
        read_abundances('not_a_shipped_dataset.csv')
    assert not get_differential_expression(
        'human_serum_bacteremia_N_PMID33535571').empty  # analysis functions take dataset names, with their contrasts
    # protein_site_glycan labels switch on the per-glycosite analysis, also for a dataset name or a plain DataFrame; explicit False wins, and labels collapsed to compositions are glycomics again
    igg = glycoproteomics_data_loader.human_serum_igg_liverdisease_N_PMID36879659
    assert 'Glycosite' in get_differential_expression('human_serum_igg_liverdisease_N_PMID36879659', random_state = 42).columns
    assert 'Glycosite' in get_differential_expression(pd.DataFrame(igg), group1 = igg.group1, group2 = igg.group2, random_state = 42).columns
    assert 'Glycosite' not in get_differential_expression(igg, glycoproteomics = False, random_state = 42).columns
    comps = igg.assign(ID = [split_glycoform_id(k)[1] for k in igg['ID']]).groupby('ID', as_index = False).sum(numeric_only = True)
    assert 'Glycosite' not in get_differential_expression(comps, group1 = igg.group1, group2 = igg.group2, random_state = 42).columns


def test_glycoworkbench():
    assert canonicalize_iupac('freeEnd--4b1D-GlcN,p(--4a1D-HexA,p--2S)--NS$MONO,Und,-H,0,freeEnd') == 'D-HexA2S(a1-4)GlcNS'
    assert canonicalize_iupac('freeEnd--4b1D-GlcN,p--NS}--?S$MONO,Und,-H,0,freeEnd') == 'GlcNSOS'
    assert canonicalize_iupac('{OS}GlcNAc') == 'GlcNAcOS'
    # glycan_to_glycoworkbench writes GlycoWorkbench's own residues and substituents, children in the lexical order of its canonical writer (GWSParser.writeGlycanOrdered)
    for glycan, gws in [("Man(a1-3)[Man(a1-6)]Man(b1-4)GlcNAc(b1-4)[Fuc(a1-6)]GlcNAc", "freeEnd--??1D-GlcNAc,p(--4b1D-GlcNAc,p--4b1D-Man,p(--3a1D-Man,p)--6a1D-Man,p)--6a1L-Fuc,p$MONO,Und,0,0,freeEnd"),
                        ("Neu5Ac9Ac(a2-6)Gal(b1-3)GalNAc", "freeEnd--??1D-GalNAc,p--3b1D-Gal,p--6a2D-NeuAc,p--9?1Ac$MONO,Und,0,0,freeEnd"), ("Gal(b1-4)GlcNAc-ol", "redEnd--??1D-GlcNAc,o--4b1D-Gal,p$MONO,Und,0,0,redEnd"),
                        ("L-4dThrHexA4en2S(a1-4)GlcNS6S", "freeEnd--??1D-GlcN,p((--4a14uHexA,p--2?1S)--6?1S)--N?1S$MONO,Und,0,0,freeEnd"), ("Bac2Ac4Ac(a1-3)FucNAc", "freeEnd--??1L-Fuc,p(--2?1NAc)--3a1D-BacNAc,p$MONO,Und,0,0,freeEnd"),
                        ("Kdo(a2-4)Kdo", "freeEnd--??2D-KDO,p--4a2D-KDO,p$MONO,Und,0,0,freeEnd"), ("{Neu5Ac(a2-?)}Gal(b1-4)GlcNAc", "freeEnd--??1D-GlcNAc,p--4b1D-Gal,p}--?a2D-NeuAc,p$MONO,Und,0,0,freeEnd"),
                        ("Neu5Gc(a2-8)Neu5Ac(a2-3/6)Gal", "freeEnd--??1D-Gal,p--3/6a2D-NeuAc,p--8a2D-NeuGc,p$MONO,Und,0,0,freeEnd")]:
        assert glycan_to_glycoworkbench(glycan) == gws
        assert canonicalize_iupac(gws) == canonicalize_iupac(glycan)
    for glycan in ["Neu4Ac5Ac(a2-3)Gal", "IdoA2S(a1-4)GlcN2S6S", "GlcNAcA(b1-3)Gal", "MurNAc(b1-4)GlcNAc", "Glc4Pyr6Pyr(b1-3)Gal", "All(b1-4)D-All", "Hex(?1-?)HexNAc", "Rha(a1-2)[D-Araf(b1-3)]Gal",
                   "Man6PEtN(a1-2)Man", "GlcOSN(a1-4)GlcA", "QuiNAc4NAc(b1-3)Gal", "Glc6PCho(b1-3)Gal", "Neu5Ac8Me(a2-3)Gal"]:
        assert canonicalize_iupac(glycan_to_glycoworkbench(glycan)) == canonicalize_iupac(glycan)
    for glycan, message in [("GlcNAc1P(a1-6)Man", "substituent"), ("Gal(b1-4)Glc1Cer", "substituent"), ("LDManHep(a1-3)Kdo", "not a residue"), ("Glc6N(b1-2)Fruf", "amino group"),
                            ("Glc2Vac6AcNMe(b1-4)GlcNAc", "not a residue"), ("{Fuc^(a1-3)|Fuc^(a1-6)}GlcNAc(b1-4)GlcNAc", "anchored floating parts"), ("Gal(b1-4)GlcNAc(b1-10)Glc", "not a linkage")]:
        with pytest.raises(ValueError, match = message):
            glycan_to_glycoworkbench(glycan)
    # the reader: alternative positions, unknown anomeric carbons, GlycoWorkbench's names (KDO, Hept, dTal, 4uHexA) and substituents (NAc, PC, PEtn, Pyr), the links that close a repeat, and fragments
    for gws, glycan in [("freeEnd--??1D-Gal,p--3/6a2D-NeuAc,p--8a2D-NeuGc,p$MONO,perMe,Na,0,freeEnd", "Neu5Gc(a2-8)Neu5Ac(a2-3/6)Gal"), ("freeEnd--??1D-GalA,p--4b?D-GalA,p$MONO,perMe,Na,0,freeEnd", "GalA(b1-4)GalA"),
                        ("freeEnd--??2D-KDO,p(--4a2D-KDO,p)--5a1L-Hept,p", "Kdo(a2-4)[L-Hep(a1-5)]Kdo"), ("freeEnd--??1D-Glc,p((--3a1D-dTal,p--2?1Ac)--4?1Me)--6a2D-NeuAc,p--9?1Ac", "6dTal2Ac(a1-3)[Neu5Ac9Ac(a2-6)]Glc4Me"),
                        ("freeEnd--??1L-Fuc,p--2?1NAc", "FucNAc"), ("freeEnd--??1D-All,p--N?1Ac", "D-AllNAc"), ("freeEnd--??1D-GalNAc,p--3b1D-Gal,p--3a2D-Neu,p--5?1NAc", "Neu5Ac(a2-3)Gal(b1-3)GalNAc"),
                        ("freeEnd--??1D-GlcNAc,p--4b1D-GalNAc,p--3/4?1S", "GalNAcOS(b1-4)GlcNAc"), ("freeEnd--??1D-Gal,p--4b1D-4uHexA,p--2?1S", "L-4dThrHexA4en2S(b1-4)Gal"),
                        ("freeEnd--??1D-GlcN,p((--3?1PC)--4?1PEtn)--6?1Pyr", "GlcN3PCho4PEtN6Pyr"), ("freeEnd--??1D-Glc--4[--4a1D-Glc,p--?]_1^3--4a1D-Glc,p", "Glc(a1-4)Glc(a1-4)Glc(a1-4)Glc(a1-4)Glc(a1-4)Glc")]:
        assert canonicalize_iupac(gws) == glycan
    with pytest.raises(ValueError, match = "fragment"):
        canonicalize_iupac("?1D-Gal,p/#bcleavage--??2D-NeuAc,p$MONO,Und,-H,0,redEnd")


def test_get_insight():
    get_insight('Gal(b1-4)Glc-ol')
    get_insight('Man(a1-3)[Man(a1-6)]Man(b1-4)GlcNAc(b1-4)GlcNAc')


def test_glytoucan_to_glycan_forward():
    result = glytoucan_to_glycan(['G26039ES', 'G65562ZE'])
    assert len(result) == 2
    assert 'Gal(b1-4)Glc-ol' in result
    assert 'Neu5Ac(a2-3)Gal(b1-3)GalNAc' in result
    # a former hand-curated alias pointed at a vaguer glycan with Neu5Ac(a2-6), an ID on several df_glycan glycans returned its alditol or a garbled copy
    assert compare_glycans(glytoucan_to_glycan('G45560HM'), 'Neu5Ac(a2-3)Gal(b1-4)GlcNAc(b1-2)Man(a1-3)[Gal(b1-4)GlcNAc(b1-2)Man(a1-6)]Man(b1-4)GlcNAc(b1-4)GlcNAc')
    assert compare_glycans(glytoucan_to_glycan('G57449OF'), 'Xyl(b1-2)[Man(a1-3)][Man(a1-6)]Man(b1-4)GlcNAc(b1-4)GlcNAc')
    assert compare_glycans(glytoucan_to_glycan('G25520XG'), 'Gal(b1-4)GlcNAc(b1-2)Man(a1-3)[Gal(b1-4)GlcNAc(b1-2)Man(a1-6)][GlcNAc(b1-4)]Man(b1-4)GlcNAc(b1-4)[Fuc(a1-6)]GlcNAc')


def test_glytoucan_to_glycan_reverse():
    result = glytoucan_to_glycan(['Gal(b1-4)Glc-ol', 'Neu5Ac(a2-3)Gal(b1-3)GalNAc'], revert=True)
    assert len(result) == 2
    assert 'G26039ES' in result
    assert 'G65562ZE' in result


def test_glytoucan_to_glycan_missing_id(capsys):
    glytoucan_to_glycan(['G26039ES', 'MISSING'])
    captured = capsys.readouterr()
    assert 'These IDs are not in our database: ' in captured.out
    assert 'MISSING' in captured.out


def test_glytoucan_to_glycan_missing_glycan(capsys):
    glytoucan_to_glycan(['Gal(b1-4)Glc-ol', 'MISSING'], revert=True)
    captured = capsys.readouterr()
    assert 'These glycans are not in our database: ' in captured.out
    assert 'MISSING' in captured.out


def test_seed_wildcard_hierarchy_basic():
    glycans = ["GalNAc", "GlcNAc", "Man"]
    labels = [1, 2, 3]
    wildcard_list = ["Gal", "Glc"]
    wildcard_name = "Hex"
    # Set random seed for reproducibility
    np.random.seed(42)
    new_glycans, new_labels = seed_wildcard_hierarchy(
        glycans, labels, wildcard_list, wildcard_name, r=1.0
    )
    assert len(new_glycans) >= len(glycans)
    assert len(new_glycans) == len(new_labels)
    assert all(label in labels for label in new_labels)


def test_seed_wildcard_hierarchy_no_matches():
    glycans = ["XXX", "YYY", "ZZZ"]
    labels = [1, 2, 3]
    wildcard_list = ["Gal", "Glc"]
    wildcard_name = "Hex"
    new_glycans, new_labels = seed_wildcard_hierarchy(
        glycans, labels, wildcard_list, wildcard_name
    )
    assert new_glycans == glycans
    assert new_labels == labels


def test_hierarchy_filter_basic():
    data = {
        'glycan': ['GalNAc1', 'GlcNAc1', 'Man1', 'GalNAc2', 'GlcNAc2',
                   'Man2', 'GalNAc3', 'GlcNAc3', 'Man3', 'GalNAc4'],
        'Species': ['sp1']*5 + ['sp2']*5,
        'Genus': ['g1']*5 + ['g2']*5,
        'Family': ['f1']*5 + ['f2']*5,
        'Order': ['o1']*5 + ['o2']*5,
        'Class': ['c1']*5 + ['c2']*5,
        'Phylum': ['p1']*5 + ['p2']*5,
        'Kingdom': ['k1']*5 + ['k2']*5,
        'Domain': ['d1']*5 + ['d2']*5
    }
    df = pd.DataFrame(data)
    train_x, val_x, train_y, val_y, _, class_list, class_converter = hierarchy_filter(
        df, rank='Domain', min_seq=1
    )
    assert len(train_x) + len(val_x) == len(set(df['glycan']))  # Check for duplicates removal
    assert len(train_y) == len(train_x)
    assert len(val_y) == len(val_x)
    assert all(isinstance(y, int) for y in train_y + val_y)
    assert len(class_list) == len(set(df['Domain']))
    assert len(class_converter) == len(class_list)
    # Any column can be the rank, not only the taxonomic ones
    _, _, _, _, _, class_list, _ = hierarchy_filter(df.rename(columns = {'Domain': 'tissue_sample'}),
                                                    rank = 'tissue_sample', min_seq = 1)
    assert class_list == ['d1', 'd2']


def test_hierarchy_filter_min_seq():
    data = {
        'glycan': ['GalNAc1', 'GlcNAc1', 'Man1', 'GalNAc2', 'GlcNAc2',
                   'Man2', 'GalNAc3', 'GlcNAc3', 'Man3', 'GalNAc4',
                   'GlcNAc4', 'Man4', 'GalNAc5', 'GlcNAc5', 'Man5'],
        'Domain': ['d1']*2 + ['d2']*13,  # d1 has 2 samples, d2 has 13
        'Kingdom': ['k1']*2 + ['k2']*13,
        'Phylum': ['p1']*2 + ['p2']*13,
        'Class': ['c1']*2 + ['c2']*13,
        'Order': ['o1']*2 + ['o2']*13,
        'Family': ['f1']*2 + ['f2']*13,
        'Genus': ['g1']*2 + ['g2']*13,
        'Species': ['s1']*2 + ['s2']*13
    }
    df = pd.DataFrame(data)
    train_x, val_x, train_y, val_y, id_val, class_list, class_converter = hierarchy_filter(
        df, rank='Domain', min_seq=3
    )
    # Only d2 should remain as it's the only one with 3 or more sequences
    assert len(class_list) == 1
    assert class_list[0] == 'd2'
    assert len(train_x) + len(val_x) < len(df)  # Some samples should be filtered out
    assert all(y == 0 for y in train_y + val_y)  # All should be mapped to 0 as only one class remains


def test_general_split_basic():
    glycans = ['G1', 'G2', 'G3', 'G4', 'G5']
    labels = [1, 2, 3, 4, 5]
    train_x, test_x, train_y, test_y = general_split(glycans, labels, test_size=0.2)
    assert len(train_x) == 4  # 80% of 5
    assert len(test_x) == 1   # 20% of 5
    assert len(train_y) == len(train_x)
    assert len(test_y) == len(test_x)
    assert set(train_y + test_y) == set(labels)


def test_general_split_reproducibility():
    glycans = ['G1', 'G2', 'G3', 'G4', 'G5']
    labels = [1, 2, 3, 4, 5]
    train_x1, test_x1, train_y1, test_y1 = general_split(glycans, labels)
    train_x2, test_x2, train_y2, test_y2 = general_split(glycans, labels)
    assert train_x1 == train_x2
    assert test_x1 == test_x2
    assert train_y1 == train_y2
    assert test_y1 == test_y2


def test_prepare_multilabel_basic():
    data = {
        'glycan': ['G1', 'G1', 'G2', 'G2', 'G3'],
        'Species': ['sp1', 'sp2', 'sp1', 'sp3', 'sp2']
    }
    df = pd.DataFrame(data)
    glycans, labels = prepare_multilabel(df, rank='Species')
    assert len(glycans) == 3  # unique glycans
    assert len(labels) == len(glycans)
    assert all(len(label) == 3 for label in labels)  # 3 unique species
    assert all(isinstance(label, list) for label in labels)
    assert all(all(isinstance(v, float) for v in label) for label in labels)


def test_prepare_multilabel_single_association():
    data = {
        'glycan': ['G1', 'G2', 'G3'],
        'Species': ['sp1', 'sp2', 'sp3']
    }
    df = pd.DataFrame(data)
    glycans, labels = prepare_multilabel(df)
    assert len(glycans) == 3
    assert len(labels) == 3
    assert all(sum(label) == 1.0 for label in labels)  # each glycan has exactly one association


def test_hierarchy_filter_with_wildcards():
    data = {
        'glycan': ['GalNAc', 'GlcNAc', 'Man', 'GalNAc(b1-4)Gal', 'GlcNAc(b1-4)GlcNAc',
                   'Man(a1-2)Man', 'GalNAc(a1-3)Gal', 'GlcNAc(b1-2)Glc', 'Man(a1-3)Man', 'GalNAc(b1-4)GlcNAc',
                   'GlcNAc(b1-3)Gal', 'Man(a1-6)Man', 'GalNAc(b1-3)GlcNAc', 'GlcNAc(a1-3)Gal', 'Man(b1-4)GlcNAc'],
        'Domain': ['d1']*8 + ['d2']*7,
        'Kingdom': ['k1']*8 + ['k2']*7,
        'Phylum': ['p1']*8 + ['p2']*7,
        'Class': ['c1']*8 + ['c2']*7,
        'Order': ['o1']*8 + ['o2']*7,
        'Family': ['f1']*8 + ['f2']*7,
        'Genus': ['g1']*8 + ['g2']*7,
        'Species': ['s1']*8 + ['s2']*7
    }
    df = pd.DataFrame(data)
    train_x, val_x, train_y, val_y, id_val, class_list, class_converter = hierarchy_filter(
        df,
        rank='Domain',
        min_seq=1,
        wildcard_seed=True,
        wildcard_list=['Gal', 'Glc'],
        wildcard_name='Hex',
        r=1.0
    )
    assert len(train_x) >= len(set(df['glycan']))  # Should have additional entries due to wildcards
    assert len(train_y) == len(train_x)
    assert len(val_y) == len(val_x)
    assert not (set(train_x) & set(val_x))  # wildcarding maps distinct sequences onto the same string
    assert all(y in [0, 1] for y in train_y + val_y)  # Check labels are properly converted
    with pytest.raises(ValueError):  # wildcard_seed needs something to wildcard
        hierarchy_filter(df, rank = 'Domain', min_seq = 1, wildcard_seed = True)


@pytest.fixture
def mock_glycan_data():
    """Create a mock PyG Data object representing a glycan"""
    data = Data(
        x=torch.tensor([[0], [1], [2], [3], [4]], dtype=torch.float),
        edge_index=torch.tensor([[0, 1], [1, 2], [2, 3], [3, 4]], dtype=torch.long).t(),
        string_labels=['Gal', 'b1-4', 'GlcNAc', 'b1-2', 'Man'],
        labels=[0, 5, 1, 8, 2]
    )
    return data


@pytest.fixture
def mock_library():
    """Create a mock glycoletter library"""
    return {
        'Gal': 0,
        'GlcNAc': 1,
        'Man': 2,
        'Hex': 3,
        'HexNAc': 4,
        'b1-4': 5,
        'a1-3': 6,
        'a1-6': 7,
        'b1-2': 8
    }

@pytest.fixture
def mock_glycan_dataset():
    """Create a list of mock glycans and labels"""
    glycans = [
        "Gal(b1-4)GlcNAc",
        "Man(a1-3)[Man(a1-6)]Man",
        "Gal(b1-4)GlcNAc(b1-2)Man"
    ]
    labels = [0, 1, 0]
    return glycans, labels


def test_augment_glycan(mock_glycan_data, mock_library):
    np.random.seed(42)
    torch.manual_seed(42)
    augmented = augment_glycan(
        mock_glycan_data,
        mock_library,
        generalization_prob=1.0  # Force augmentation
    )
    assert isinstance(augmented, Data)
    assert len(augmented.string_labels) == len(mock_glycan_data.string_labels)
    assert augmented.string_labels != mock_glycan_data.string_labels
    assert all(label in mock_library or label in ['Hex', 'HexNAc'] or '-' in label
              for label in augmented.string_labels)


def test_augmented_glycan_dataset(mock_glycan_data, mock_library):
    np.random.seed(42)
    torch.manual_seed(42)
    dataset = [mock_glycan_data]
    augmented_dataset = AugmentedGlycanDataset(
        dataset,
        mock_library,
        augment_prob=1.0,  # Force augmentation
        generalization_prob=1.0  # Force wildcarding
    )
    assert len(augmented_dataset) == len(dataset)
    item = augmented_dataset[0]
    assert isinstance(item, Data)
    assert item.string_labels != mock_glycan_data.string_labels


def test_dataset_to_graphs(mock_glycan_dataset, mock_library):
    glycans, labels = mock_glycan_dataset
    data_list = dataset_to_graphs(
        glycans,
        labels,
        libr=mock_library,
        label_type=torch.long
    )
    assert len(data_list) == len(glycans)
    assert all(isinstance(data, Data) for data in data_list)
    assert all(hasattr(data, 'y') for data in data_list)
    assert all(data.y.dtype == torch.long for data in data_list)
    data_list = dataset_to_graphs(
        glycans[:2],
        labels[:2],
        label_type=torch.long
    )


def test_dataset_to_dataloader(mock_glycan_dataset, mock_library):
    glycans, labels = mock_glycan_dataset
    extra_features = [0.5] * len(glycans)

    dataloader = dataset_to_dataloader(
        glycans,
        labels,
        libr=mock_library,
        batch_size=2,
        extra_feature=extra_features,
        augment_prob=0.5
    )
    assert isinstance(dataloader, torch.utils.data.DataLoader)
    assert dataloader.batch_size == 2
    # Check first batch
    batch = next(iter(dataloader))
    assert hasattr(batch, 'y')
    assert hasattr(batch, 'train_idx')
    dataloader = dataset_to_dataloader(
        glycans[:2],
        labels[:2],
        batch_size = 2,
        extra_feature = extra_features,
        augment_prob = 0.5
    )
    # GIFFLAR consumes molecular heterographs, which needs the other builder and the other collator
    hetero_loader = dataset_to_dataloader(glycans, labels, batch_size = 2, hetero = True)
    batch = next(iter(hetero_loader))
    assert isinstance(batch, HeteroDataBatch)
    assert set(batch.x_dict) == {"atoms", "bonds", "monosacchs"} and ("bonds", "coboundary",
                                                                      "bonds") in batch.edge_index_dict
    assert prep_model("GIFFLAR", 2)(batch.to(device)).shape[
               0] == 2  # prep_model puts the model on the GPU when there is one
    with pytest.warns(UserWarning):
        dataset_to_dataloader(glycans + ["{Fuc(a1-3)}Gal(b1-4)GlcNAc"], labels + [0], batch_size = 2, hetero = True)
    with pytest.raises(ValueError):
        dataset_to_dataloader(["{Fuc(a1-3)}Gal(b1-4)GlcNAc"], [0], hetero = True)
    with pytest.warns(UserWarning):  # the atom-level graph has no slot for either
        dataset_to_dataloader(glycans, labels, batch_size = 2, hetero = True, extra_feature = extra_features,
                              augment_prob = 0.5)


def test_split_data_to_train(mock_glycan_dataset, mock_library):
    glycans, labels = mock_glycan_dataset
    # Split data for test
    train_glycans = glycans[:2]
    val_glycans = glycans[2:]
    train_labels = labels[:2]
    val_labels = labels[2:]
    extra_train = [0.5] * len(train_glycans)
    extra_val = [0.5] * len(val_glycans)
    loaders = split_data_to_train(
        train_glycans,
        val_glycans,
        train_labels,
        val_labels,
        libr=mock_library,
        batch_size=1,
        extra_feature_train=extra_train,
        extra_feature_val=extra_val,
        augment_prob=0.5
    )
    assert 'train' in loaders
    assert 'val' in loaders
    assert isinstance(loaders['train'], torch.utils.data.DataLoader)
    assert isinstance(loaders['val'], torch.utils.data.DataLoader)
    # Check validation loader has no augmentation
    val_batch = next(iter(loaders['val']))
    assert hasattr(val_batch, 'y')
    assert hasattr(val_batch, 'train_idx')
    loaders = split_data_to_train(
        train_glycans,
        val_glycans,
        train_labels,
        val_labels,
        batch_size=1,
        extra_feature_train=extra_train,
        extra_feature_val=extra_val,
        augment_prob=0.5
    )


def test_dataset_to_graphs_caching(mock_glycan_dataset, mock_library):
    glycans, labels = mock_glycan_dataset
    # Add duplicate glycan
    glycans = glycans + [glycans[0]]
    labels = labels + [labels[0]]
    data_list = dataset_to_graphs(
        glycans,
        labels,
        libr=mock_library
    )
    assert len(data_list) == len(glycans)
    # Check that duplicate glycans have same structure but different objects
    assert torch.equal(data_list[0].labels, data_list[-1].labels)
    assert torch.equal(data_list[0].edge_index, data_list[-1].edge_index)
    assert id(data_list[0]) != id(data_list[-1])


def test_augment_glycan_no_change(mock_glycan_data, mock_library):
    augmented = augment_glycan(
        mock_glycan_data,
        mock_library,
        generalization_prob=0.0  # Prevent augmentation
    )
    assert augmented.string_labels == mock_glycan_data.string_labels
    assert augmented.labels == mock_glycan_data.labels


def test_dataset_to_dataloader_batch_size(mock_glycan_dataset, mock_library):
    glycans, labels = mock_glycan_dataset
    # Test with different batch sizes
    for batch_size in [1, 2, len(glycans)]:
        dataloader = dataset_to_dataloader(
            glycans,
            labels,
            libr=mock_library,
            batch_size=batch_size
        )
        assert dataloader.batch_size == batch_size
        _ = next(iter(dataloader))


@pytest.fixture(params=[
    'regression',
    'classification',
    'multilabel'
])
def mode(request):
    return request.param


@pytest.fixture
def expected_metrics(mode):
    metrics_map = {
        'regression': ['loss', 'mse', 'mae', 'r2'],
        'classification': ['loss', 'acc', 'mcc', 'auroc'],
        'multilabel': ['loss', 'acc', 'mcc', 'lrap', 'ndcg']
    }
    return metrics_map[mode]


@pytest.fixture
def mock_model(mode):
    """Create a mock model that adapts its output size based on the mode"""
    class SimpleModel(nn.Module):
        def __init__(self, output_size):
            super().__init__()
            self.embedding = nn.Embedding(10, 32)
            self.fc = nn.Linear(32, output_size)
            self.bn = nn.BatchNorm1d(32)

        def forward(self, x, edge_index, batch):
            x = self.embedding(x)
            x = self.bn(x)
            graph_embed = torch.zeros(batch.max().item() + 1, x.size(1),
                                    device=x.device)
            graph_embed.index_add_(0, batch, x)
            out = self.fc(graph_embed)
            return out
    output_sizes = {
        'regression': 1,
        'classification': 2,
        'multilabel': 2
    }
    return SimpleModel(output_sizes[mode]).to(device)


@pytest.fixture
def mock_dataloader(mode):
    class MockData:
        def __init__(self, mode):
            # Node features for 6 nodes across 2 graphs
            self.labels = torch.tensor([0, 1, 0, 1, 0, 1], dtype=torch.long)
            # Edge connections
            self.edge_index = torch.tensor([[0, 1, 2, 3, 4, 5],
                                          [1, 2, 0, 4, 5, 3]], dtype=torch.long)
            # Batch assignments: first 3 nodes to first graph, last 3 to second
            self.batch = torch.tensor([0, 0, 0, 1, 1, 1], dtype=torch.long)
            # Adapt y based on mode
            if mode == 'regression':
                self.y = torch.tensor([0.5, 1.5], dtype=torch.float)
            elif mode == 'classification':
                self.y = torch.tensor([0, 1], dtype=torch.long)
            else:  # multilabel
                self.y = torch.tensor([[1.0, 0.0], [0.0, 1.0]], dtype=torch.float)
    class MockLoader:
        def __init__(self, data_list):
            self.data_list = data_list
        def __iter__(self):
            return iter(self.data_list)
        def __len__(self):
            return len(self.data_list)
    mock_data_list = [MockData(mode=mode) for _ in range(3)]
    loader = MockLoader(mock_data_list)
    return {'train': loader, 'val': loader}


@pytest.fixture
def mock_xgb_data():
    X_train = pd.DataFrame({
        'feature1': [1, 2, 3],
        'feature2': [4, 5, 6]
    })
    X_test = pd.DataFrame({
        'feature1': [7, 8, 9],
        'feature2': [10, 11, 12]
    })
    y_train = [0, 1, 0]
    y_test = [1, 0, 1]
    return X_train, X_test, y_train, y_test


def test_early_stopping():
    early_stopping = EarlyStopping(patience=2, verbose=True)
    model = Mock()
    # Should not stop after first higher loss
    early_stopping(0.5, model)
    early_stopping(0.6, model)
    assert not early_stopping.early_stop
    # Should stop after patience exceeded
    early_stopping(0.7, model)
    assert early_stopping.early_stop
    # Should reset counter on improvement
    early_stopping = EarlyStopping(patience=2)
    early_stopping(0.5, model)
    early_stopping(0.4, model)  # Improvement
    early_stopping(0.45, model)  # Worse
    assert not early_stopping.early_stop  # Counter should have reset


def test_batch_norm_stats(mock_model):
    # Test disabling
    disable_running_stats(mock_model)
    assert mock_model.bn.momentum == 0
    assert hasattr(mock_model.bn, 'backup_momentum')
    # Test enabling
    enable_running_stats(mock_model)
    assert mock_model.bn.momentum == mock_model.bn.backup_momentum


@patch('torch.cuda.is_available', return_value=False)
def test_poly1_cross_entropy_loss(_):
    criterion = Poly1CrossEntropyLoss(num_classes=3, epsilon=1.0)
    logits = torch.tensor([[2.0, 1.0, 0.0], [0.0, 2.0, 1.0]])
    labels = torch.tensor([0, 1])
    loss = criterion(logits, labels)
    assert isinstance(loss, torch.Tensor)
    assert loss.ndim == 0  # Scalar tensor
    criterion = Poly1CrossEntropyLoss(num_classes=3, epsilon=1.0, reduction="sum")
    loss = criterion(logits, labels)
    labels = torch.tensor([[1, 0, 0], [0, 1, 0]])
    loss = criterion(logits, labels)


def test_sam_optimizer(mock_model, mode):
    if mode == "classification":
        # Create a dummy input and target
        x = torch.randint(0, 10, (6,)).to(device)  # 6 nodes with features in range [0, 10)
        edge_index = torch.tensor([[0, 1, 2], [1, 2, 0]], dtype=torch.long).to(device)  # Some edges
        batch = torch.tensor([0, 0, 0, 1, 1, 1]).to(device)  # Two graphs
        target = torch.tensor([0, 1]).to(device)  # Labels for the two graphs
        # Create optimizer
        sam = SAM(
            mock_model.parameters(),
            base_optimizer=torch.optim.SGD,
            rho=0.5,
            adaptive=True,
            lr=0.1
        )
        # Forward pass
        output = mock_model(x, edge_index, batch)
        loss = torch.nn.functional.cross_entropy(output, target).to(device)
        # Backward pass to create gradients
        loss.backward()
        # Now test SAM steps
        sam.first_step(zero_grad=True)
        # Another forward-backward pass
        output = mock_model(x, edge_index, batch)
        loss = torch.nn.functional.cross_entropy(output, target).to(device)
        loss.backward()
        sam.second_step(zero_grad=True)
        # Verify state
        assert hasattr(sam, 'base_optimizer')
        assert isinstance(sam.base_optimizer, torch.optim.SGD)


def test_sam_optimizer_state():
    # Create a simple model for testing
    model = torch.nn.Linear(2, 2)
    # Create dummy data
    x = torch.randn(4, 2)
    y = torch.tensor([0, 1, 0, 1])
    # Initialize SAM
    sam = SAM(
        model.parameters(),
        base_optimizer=torch.optim.SGD,
        rho=0.5,
        adaptive=True,
        lr=0.1
    )
    # Initial parameter values
    initial_params = {name: param.clone() for name, param in model.named_parameters()}
    # Forward pass
    output = model(x)
    loss = torch.nn.functional.cross_entropy(output, y)
    loss.backward()
    # First step
    sam.first_step(zero_grad=True)
    # Check parameters were updated
    for name, param in model.named_parameters():
        assert not torch.equal(param, initial_params[name]), f"Parameters {name} were not updated in first step"
    # Store parameters after first step
    params_after_first = {name: param.clone() for name, param in model.named_parameters()}
    # Another forward-backward pass
    output = model(x)
    loss = torch.nn.functional.cross_entropy(output, y)
    loss.backward()
    # Second step
    sam.second_step(zero_grad=True)
    # Check parameters were updated again
    for name, param in model.named_parameters():
        assert not torch.equal(param, params_after_first[name]), f"Parameters {name} were not updated in second step"
    # a parameter without a gradient is skipped by both steps and the surrogate gap, and a loaded state keeps the base optimizer's groups shared
    frozen = torch.nn.Parameter(torch.ones(2))
    sam = SAM(list(model.parameters()) + [frozen], torch.optim.SGD, lr = 0.1, alpha = 0.1)
    for step in (sam.first_step, sam.second_step):
        torch.nn.functional.cross_entropy(model(x), y).backward()
        step(zero_grad = True)
    assert torch.equal(frozen.detach(), torch.ones(2))
    sam.load_state_dict(sam.state_dict())
    assert sam.base_optimizer.param_groups is sam.param_groups


def test_sam_optimizer_zero_grad():
    model = torch.nn.Linear(2, 2)
    x = torch.randn(4, 2)
    y = torch.tensor([0, 1, 0, 1])
    sam = SAM(
        model.parameters(),
        base_optimizer=torch.optim.SGD,
        rho=0.5,
        adaptive=True,
        lr=0.1
    )
    # Forward and backward pass
    output = model(x)
    loss = torch.nn.functional.cross_entropy(output, y)
    loss.backward()
    # Check gradients exist
    assert all(p.grad is not None for p in model.parameters())
    # Test zero_grad
    sam.zero_grad()
    assert all(p.grad is None or torch.all(p.grad == 0) for p in model.parameters())


def test_gsam_gradient_decompose_coverage():
  """Minimal test to cover _gradient_decompose method for GSAM"""
  model = nn.Linear(2, 1).to(device)
  x = torch.randn(4, 2, device=device)
  y = torch.randn(4, 1, device=device)
  criterion = nn.MSELoss()
  optimizer = SAM(model.parameters(), torch.optim.SGD, lr=0.1, alpha=0.1)
  assert optimizer.minimize_surrogate_gap == True
  optimizer.zero_grad()
  loss1 = criterion(model(x), y)
  loss1.backward()
  optimizer.first_step(zero_grad=True)
  loss2 = criterion(model(x), y)
  loss2.backward()
  optimizer.second_step(zero_grad=True)


@patch('torch.cuda.is_available', return_value=False)
def test_training_setup(_, mock_model):
    optimizer, scheduler, criterion = training_setup(
        mock_model,
        lr=0.001,
        mode='multiclass',
        num_classes=3
    )
    assert isinstance(optimizer, SAM)
    assert isinstance(scheduler, WarmupScheduler)
    assert isinstance(criterion, Poly1CrossEntropyLoss)
    optimizer, scheduler, criterion = training_setup(
        mock_model,
        lr=0.001,
        mode='multiclass',
        num_classes=3,
        warmup_epochs=0
    )
    assert isinstance(optimizer, SAM)
    assert isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau)
    assert isinstance(criterion, Poly1CrossEntropyLoss)
    optimizer, scheduler, criterion = training_setup(
        mock_model,
        lr=0.001,
        mode='multilabel'
    )
    assert isinstance(optimizer, SAM)
    assert isinstance(scheduler, WarmupScheduler)
    assert isinstance(criterion, nn.BCEWithLogitsLoss)
    optimizer, scheduler, criterion = training_setup(
        mock_model,
        lr=0.001,
        mode='binary'
    )
    assert not isinstance(optimizer, SAM)
    assert isinstance(scheduler, WarmupScheduler)
    assert isinstance(criterion, Poly1CrossEntropyLoss)
    optimizer, scheduler, criterion = training_setup(
        mock_model,
        lr=0.001,
        mode='regression'
    )
    assert not isinstance(optimizer, SAM)
    assert isinstance(scheduler, WarmupScheduler)
    assert isinstance(criterion, torch.nn.MSELoss)
    try:
        optimizer, scheduler, criterion = training_setup(
        mock_model,
        lr=0.001,
        mode='multiclass',
        num_classes=2
        )
        return False
    except ValueError:
        pass
    try:
        optimizer, scheduler, criterion = training_setup(
        mock_model,
        lr=0.001,
        mode='wrong',
        num_classes=2
        )
        return False
    except ValueError:
        pass


def test_warmup_scheduler_hands_over_to_the_base_scheduler():
    model = nn.Linear(2, 1)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    plateau = WarmupScheduler(optimizer, ReduceLROnPlateau(optimizer), warmup_epochs = 1)
    stepwise = WarmupScheduler(optimizer, torch.optim.lr_scheduler.StepLR(optimizer, step_size = 1), warmup_epochs = 1)
    model(torch.zeros(1, 2)).sum().backward()
    optimizer.step()  # torch warns if a scheduler steps before the optimizer ever has
    plateau.step()
    plateau.step(metrics = 0.5)  # a plateau scheduler needs the metric
    stepwise.step()
    stepwise.step()  # a step scheduler does not


def test_train_ml_model(mock_xgb_data):
    X_train, X_test, y_train, y_test = mock_xgb_data
    # Test classification
    model = train_ml_model(
        X_train, X_test, y_train, y_test,
        mode='classification',
        feature_calc=False
    )
    assert isinstance(model, xgb.XGBClassifier)
    with pytest.raises(ValueError):
        train_ml_model(X_train, X_test, y_train, y_test, mode = 'nonsense', feature_calc = False)
    # Test regression
    model = train_ml_model(
        X_train, X_test, y_train, y_test,
        mode = 'regression',
        feature_calc = False
    )
    assert isinstance(model, xgb.XGBRegressor)
    # Test feature calculation
    X_train = ["Neu5Ac(a2-3)Gal(b1-4)Glc", "Fuc(a1-3)[Gal(b1-4)]GlcNAc", "Glc(a1-4)Glc"]
    X_test = ["Fuc(a1-2)Gal(b1-4)Glc", "Man(b1-4)GlcNAc(b1-4)[Fuc(a1-6)]GlcNAc", "Neu5Ac(a2-6)GalNAc"]
    # A tree model reads features positionally, so the two frames must agree on column order and not just on the column set
    _, feat_train, feat_test = train_ml_model(X_train, X_test, y_train, y_test, mode = 'classification',
                                              feature_calc = True, return_features = True, feature_set = ['known'])
    assert list(feat_train.columns) == list(feat_test.columns)
    model = train_ml_model(
        X_train, X_test, y_train, y_test,
        mode='classification',
        feature_calc=False
    )
    additional_train = pd.DataFrame({'abc': [0, 1, 2], 'def': [3, 4, 5]})
    additional_test = pd.DataFrame({'abc': [9, 8, 7], 'def': [6, 5, 4]})
    model, train, test = train_ml_model(
        X_train, X_test, y_train, y_test,
        mode='classification',
        feature_calc=True,
        feature_set=['terminal'],
        return_features=True,
        additional_features_train=additional_train,
        additional_features_test=additional_test
    )
    assert isinstance(model, xgb.XGBClassifier)
    assert isinstance(train, pd.DataFrame)
def test_analyze_ml_model(mock_show, mock_xgb_data):
    X_train, X_test, y_train, y_test = mock_xgb_data
    model = train_ml_model(X_train, X_test, y_train, y_test, mode='classification')
    analyze_ml_model(model)
    mock_show.assert_called_once()
    assert mock_show.call_args[0][0].axes[0]._tick_opts['x']['glyphs'] == 'glycan'


def test_get_mismatch(mock_xgb_data):
    X_train, X_test, y_train, y_test = mock_xgb_data
    model = train_ml_model(X_train, X_test, y_train, y_test, mode='classification')
    mismatches = get_mismatch(model, X_test, y_test, n=2)
    assert isinstance(mismatches, list)
    assert all(isinstance(m, tuple) and len(m) == 2 for m in mismatches)
    assert len(mismatches) <= 2


# Tests for SweetNet
def test_sweetnet_initialization():
    model = SweetNet(lib_size=100, num_classes=2, hidden_dim=64)
    assert isinstance(model, torch.nn.Module)
    assert model.lin3.out_features == 2
    assert model.item_embedding.num_embeddings == 101  # lib_size + 1


def test_sweetnet_forward():
    model = SweetNet(lib_size=100, num_classes=1, hidden_dim=64)
    batch_size = 3
    num_nodes = 5
    # Create dummy inputs
    x = torch.randint(0, 100, (num_nodes,))
    edge_index = torch.tensor([[0, 1, 2, 3], [1, 2, 3, 4]], dtype=torch.long)
    batch = torch.tensor([0, 0, 1, 1, 2])  # Assign nodes to 3 different graphs
    # Test normal forward pass
    output = model(x, edge_index, batch)
    assert output.shape == (batch_size,)
    # Test inference mode
    output, embedding = model(x, edge_index, batch, inference=True)
    assert isinstance(output, torch.Tensor)
    assert isinstance(embedding, torch.Tensor)


# Tests for NSequonPred
def test_nsequon_pred_initialization():
    model = NSequonPred()
    assert isinstance(model, torch.nn.Module)
    assert model.fc4.out_features == 1


def test_nsequon_pred_forward():
    model = NSequonPred()
    batch_size = 2
    input_dim = 1280
    x = torch.randn(batch_size, input_dim)
    output = model(x)
    assert output.shape == (batch_size, 1)


# Tests for sigmoid_range and SigmoidRange
def test_sigmoid_range():
    x = torch.tensor([0.0, 1.0, 2.0])
    low, high = -1.0, 1.0
    result = sigmoid_range(x, low, high)
    assert torch.all(result >= low)
    assert torch.all(result <= high)


def test_sigmoid_range_module():
    module = SigmoidRange(-1.0, 1.0)
    x = torch.tensor([0.0, 1.0, 2.0])
    result = module(x)
    assert torch.all(result >= -1.0)
    assert torch.all(result <= 1.0)


# Tests for LectinOracle
def test_lectin_oracle_initialization():
    model = LectinOracle(input_size_glyco=100)
    assert isinstance(model, torch.nn.Module)
    assert model.num_classes == 1
    assert model.input_size_glyco == 100


def test_lectin_oracle_forward():
    model = LectinOracle(input_size_glyco=100)
    batch_size = 2
    num_nodes = 4
    # Create dummy inputs
    prot = torch.randn(batch_size, 960)
    nodes = torch.randint(0, 100, (num_nodes,))
    edge_index = torch.tensor([[0, 1, 2], [1, 2, 3]], dtype=torch.long)
    batch = torch.tensor([0, 0, 1, 1])
    # Test normal forward pass
    output = model(prot, nodes, edge_index, batch)
    assert output.shape == (batch_size, 1)
    # Test inference mode
    output, prot_emb, glyco_emb = model(prot, nodes, edge_index, batch, inference=True)
    assert isinstance(output, torch.Tensor)
    assert isinstance(prot_emb, torch.Tensor)
    assert isinstance(glyco_emb, torch.Tensor)
    model.eval()  # without dropout, one pass instead of the mean over eight dropout masks
    assert model(prot, nodes, edge_index, batch).shape == (batch_size, 1)


def test_lectin_oracle_flex_forward():
    model = LectinOracle_flex(input_size_glyco=100)
    batch_size = 2
    num_nodes = 4
    # Create dummy inputs
    prot = prot_to_coded(["MKVSAAALAVILIATALCAPASASPYSSDTTPCCFAYIARPLPRAHIKEYFYTSGKCSNPAVVFVTRKNRQVCANPEKKWVREYINSLEMS"])
    prot = torch.tensor(prot, dtype=torch.float)
    prot = prot.repeat(batch_size, 1)
    nodes = torch.randint(0, 100, (num_nodes,))
    edge_index = torch.tensor([[0, 1, 2], [1, 2, 3]], dtype=torch.long)
    batch = torch.tensor([0, 0, 1, 1])
    # Test normal forward pass
    output = model(prot, nodes, edge_index, batch)
    assert output.shape == (batch_size, 1)
    # Test inference mode
    output, prot_emb, glyco_emb = model(prot, nodes, edge_index, batch, inference=True)
    assert isinstance(output, torch.Tensor)
    assert isinstance(prot_emb, torch.Tensor)
    assert isinstance(glyco_emb, torch.Tensor)
    model.eval()  # without dropout, one pass instead of the mean over eight dropout masks
    assert model(prot, nodes, edge_index, batch).shape == (batch_size, 1)


# Tests for init_weights
def test_init_weights():
    model = torch.nn.Linear(10, 5)
    # Test sparse initialization
    init_weights(model, mode='sparse', sparsity=0.1)
    assert torch.sum(model.weight == 0) > 0
    # Test kaiming initialization
    init_weights(model, mode='kaiming')
    assert not torch.all(model.weight == 0)
    # Test xavier initialization
    init_weights(model, mode='xavier')
    assert not torch.all(model.weight == 0)
    try:
        init_weights(model, mode='wrong')
        return False
    except:
        pass


# Tests for prep_model
@pytest.mark.parametrize("model_type,num_classes,expected_class", [
    ("SweetNet", 1, SweetNet),
    ("LectinOracle", 2, LectinOracle),
    ("LectinOracle_flex", 1, LectinOracle_flex),
    ("NSequonPred", 1, NSequonPred),
])


def test_prep_model(model_type: str, num_classes: int, expected_class: type):
    mock_lib = {"A": 0, "B": 1, "C": 2}
    model = prep_model(model_type, num_classes, libr=mock_lib, trained=False)
    assert isinstance(model, expected_class)
    device = next(model.parameters()).device
    assert str(device).startswith("cuda" if torch.cuda.is_available() else "cpu")


def test_prep_model_trained():
    try:
      model = prep_model("LectinOracle", num_classes=1, trained=True)
      assert isinstance(model, LectinOracle)
      with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        model = prep_model("SweetNet", num_classes=1, trained=True)
        assert isinstance(model, SweetNet)
        model = prep_model("GIFFLAR", num_classes=1, trained=True)
        assert model.head[-1].out_features > 1  # the class count comes from the checkpoint, not from num_classes
      with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)  # nothing is overridden, so nothing warns, when the class count is left to the checkpoint
        assert prep_model("SweetNet", trained=True).lin3.out_features > 1
        assert prep_model("GIFFLAR", trained=True).head[-1].out_features > 1
      with pytest.raises(ValueError, match="num_classes is required"):
        prep_model("SweetNet")
    except (LocalEntryNotFoundError, HfHubHTTPError) as e:
      pytest.skip(f"HuggingFace Hub unavailable: {e}")


@pytest.mark.parametrize("invalid_input", [
    {"model_type": "InvalidModel", "num_classes": 1},
    {"model_type": "SweetNet", "num_classes": 1075, "hidden_dim": 64, "trained": True},
])


def test_prep_model_invalid_inputs(invalid_input):
    with pytest.raises((ValueError, Exception)):
        prep_model(**invalid_input)


@pytest.fixture
def sample_data():
    glycans = ["Gal(b1-3)[Neu5Ac(a2-6)]GalNAc", "Neu5Ac(a2-3)Gal(b1-3)GalNAc"]
    protein = "MAEGEITTFTALTEKFNLPPGNYKKPKLLYCSNGGHFLRILPDGTVDGTRDRSDQHIQLQLSAESVGEVYIKSTETGQYLAMDTDGLLYGSQTPNEECLFLERLEENHYNTYISKKHAEKNWFVGLKKNGSCKRGPRTHYGQKAILFLPLPV"
    mock_embeddings = np.random.rand(960).tolist()
    prot_dict = {protein: mock_embeddings}
    return {
        'glycans': glycans,
        'protein': protein,
        'prot_dict': prot_dict,
        'mock_embeddings': mock_embeddings
    }


@pytest.fixture
def mock_models():
    class MockSweetNet(torch.nn.Module):
        def forward(self, x, edge_index, batch, inference=False):
            batch_size = max(batch).item() + 1
            if inference:
                return torch.randn(batch_size, 2), torch.randn(batch_size, 128)
            return torch.randn(batch_size, 2)
    class MockLectinOracle(torch.nn.Module):
        def forward(self, prot, x, edge_index, batch, inference=False):
            batch_size = max(batch).item() + 1
            return torch.tensor([[float(i)] for i in range(batch_size)], dtype=torch.float64)
    class MockNSequonPred(torch.nn.Module):
        def forward(self, x):
            return torch.randn(x.shape[0], 1)
    return {
        'sweetnet': MockSweetNet().to(device).eval(),
        'lectin_oracle': MockLectinOracle().to(device).eval(),
        'nsequon_pred': MockNSequonPred().to(device).eval()
    }


def test_simple_dataset():
    x = [[1.0, 2.0], [3.0, 4.0]]
    y = [0.5, 1.5]
    dataset = SimpleDataset(x, y)
    assert len(dataset) == 2
    x_tensor, y_tensor = dataset[0]
    assert isinstance(x_tensor, torch.FloatTensor)
    assert isinstance(y_tensor, torch.FloatTensor)
    assert torch.equal(x_tensor, torch.FloatTensor([1.0, 2.0]))
    assert torch.equal(y_tensor, torch.FloatTensor([0.5]))


def test_sigmoid():
    # Test basic sigmoid functionality
    assert abs(sigmoid(0) - 0.5) < 1e-6
    assert sigmoid(100) > 0.99999
    assert sigmoid(-100) < 0.00001
    # Test with different inputs
    test_values = [-1.0, 0.0, 1.0, 2.0, -2.0]
    for x in test_values:
        y = sigmoid(x)
        assert 0 <= y <= 1
    assert sigmoid(torch.tensor(0.0)) == pytest.approx(0.5)  # tensors and numpy scalars are unwrapped with .item()


def test_glycans_to_emb(sample_data, mock_models):
    glycans = sample_data['glycans']
    model = mock_models['sweetnet']
    # Test representation mode
    rep_df = glycans_to_emb(glycans, model, rep=True)
    assert isinstance(rep_df, pd.DataFrame)
    assert len(rep_df) == len(glycans)
    # Test multilabel mode
    rep_df = glycans_to_emb(glycans, model, rep=False, multilabel=True)
    assert isinstance(rep_df, pd.DataFrame)
    assert len(rep_df) == len(glycans)
    # Test prediction mode
    class_list = ['class1', 'class2']
    preds = glycans_to_emb(glycans, model, rep=False, class_list=class_list)
    assert isinstance(preds, list)
    assert len(preds) == len(glycans)
    assert all(p in class_list for p in preds)
    # GIFFLAR reads molecular heterographs; a glycan without one (unknown linkage) comes back as a NaN row in place
    model = prep_model("GIFFLAR", 2)
    rep_df = glycans_to_emb(glycans + ["Fuc(a1-?)Gal"], model, rep = True)
    assert len(rep_df) == len(glycans) + 1 and rep_df.iloc[-1].isna().all() and not rep_df.iloc[:-1].isna().any().any()
    preds = glycans_to_emb(glycans + ["Fuc(a1-?)Gal"], model, rep = False, class_list = class_list)
    assert preds[-1] is None and all(p in class_list for p in preds[:-1])


def test_get_multi_pred(sample_data, mock_models):
    model = mock_models['lectin_oracle']
    results = get_multi_pred(
        prot=sample_data['protein'],
        glycans=sample_data['glycans'],
        model=model,
        prot_dic=sample_data['prot_dict']
    )
    assert isinstance(results, list)
    assert len(results) == len(sample_data['glycans'])
    with pytest.raises(KeyError):  # no stored embedding and no flex model to compute one
        get_multi_pred(prot = sample_data['protein'], glycans = sample_data['glycans'], model = model, prot_dic = {})
    # Test with background correction
    correction_df = pd.DataFrame({
        'motif': sample_data['glycans'],
        'pred': pd.Series([0.1, 0.2], dtype=np.float64)
    })
    results_corrected = get_multi_pred(
        prot=sample_data['protein'],
        glycans=sample_data['glycans'],
        model=model,
        prot_dic=sample_data['prot_dict'],
        background_correction=True,
        correction_df=correction_df
    )
    assert len(results_corrected) == len(sample_data['glycans'])
    results_corrected = get_multi_pred(
        prot=sample_data['protein'],
        glycans=sample_data['glycans'],
        model=model,
        prot_dic=sample_data['prot_dict'],
        background_correction=True,
        correction_df=correction_df,
        flex=True
    )
    zeroed = pd.DataFrame({'motif': sample_data['glycans'], 'pred': pd.Series([0.0, 0.0], dtype=np.float64)})
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # a background of exactly 0 is a real value, not a miss
        get_multi_pred(prot=sample_data['protein'], glycans=sample_data['glycans'], model=model,
                       prot_dic=sample_data['prot_dict'], background_correction=True, correction_df=zeroed)
    correction_df = pd.DataFrame({
        'motif': sample_data['glycans'][:-1],
        'pred': pd.Series([0.1], dtype=np.float64)
    })
    # A glycan with no entry stays uncorrected, which has to be reported per glycan rather than inferred from a background of exactly 0
    with pytest.warns(UserWarning):
        results_corrected = get_multi_pred(
            prot=sample_data['protein'],
            glycans=sample_data['glycans'],
            model=model,
            prot_dic=sample_data['prot_dict'],
            background_correction=True,
            correction_df=correction_df
        )
    assert len(results_corrected) == len(sample_data['glycans'])


def test_get_lectin_preds(sample_data, mock_models):
    model = mock_models['lectin_oracle']
    # Test basic functionality
    df = get_lectin_preds(
        prot=sample_data['protein'],
        glycans=sample_data['glycans'],
        model=model,
        prot_dic=sample_data['prot_dict']
    )
    assert isinstance(df, pd.DataFrame)
    assert 'motif' in df.columns
    assert 'pred' in df.columns
    assert len(df) == len(sample_data['glycans'])
    try:
        df = get_lectin_preds(
        prot=sample_data['protein'],
        glycans=sample_data['glycans'],
        model=model,
        prot_dic=None
        )
        return False
    except:
        pass
    # Test with background correction
    correction_df = pd.DataFrame({
        'motif': sample_data['glycans'],
        'pred': pd.Series([0.1, 0.2], dtype=np.float64)
    })
    df_corrected = get_lectin_preds(
        prot=sample_data['protein'],
        glycans=sample_data['glycans'],
        model=model,
        prot_dic=sample_data['prot_dict'],
        background_correction=True,
        correction_df=correction_df
    )
    assert len(df_corrected) == len(sample_data['glycans'])


def test_get_esmc_representations(sample_data):
    # It's in fair-esm, nothing we can do about it on our end
    warnings.filterwarnings("ignore", category=FutureWarning,
                         message="You are using `torch.load` with `weights_only=False`.*")
    class MockESMC(torch.nn.Module):
      def encode(self, protein):
        return torch.zeros(1, 100, 960)
      def logits(self, protein_tensor, config):
        class MockLogitsOutput:
          def __init__(self):
            self.embeddings = torch.randn(1, 100, 960)
        return MockLogitsOutput()
    model = MockESMC()
    proteins = [sample_data['protein']]
    with patch.dict(sys.modules, {'esm.sdk.api': None}):
        result = get_esmc_representations(proteins, model)
    assert isinstance(result, dict)
    assert len(result) == len(set(proteins))
    assert all(isinstance(v, list) for v in result.values())
    assert all(len(v) == 960 for v in result.values())
    with patch.dict(sys.modules, {'esm.sdk.api': None}), pytest.raises(ImportError, match = 'install esm'):  # without esm, only a model exposing encode/logits can stand in
        get_esmc_representations(proteins, object())


def test_get_Nsequon_preds(sample_data, mock_models):
    model = mock_models['nsequon_pred']
    sequences = [
        "zzzzzzzzzzzzzzzzzzzNGSzzzzzzzzzzzzzzzzzz",
        "zzzzzzzzzzzzzzzzzzzNATzzzzzzzzzzzzzzzzzz"
    ]
    df = get_Nsequon_preds(
        prots=sequences,
        model=model,
        prot_dic={seq: sample_data['mock_embeddings'] for seq in sequences}
    )
    assert isinstance(df, pd.DataFrame)
    assert 'seq' in df.columns
    assert 'glycosylated' in df.columns
    assert len(df) == len(sequences)
    assert all(0 <= p <= 1 for p in df['glycosylated'])


def test_mock_data(mock_dataloader):
    """Helper function to verify mock data structure"""
    data = next(iter(mock_dataloader['train']))
    assert hasattr(data, 'labels')
    assert hasattr(data, 'y')
    assert hasattr(data, 'edge_index')
    assert hasattr(data, 'batch')
    assert isinstance(data.labels, torch.Tensor)
    assert isinstance(data.y, torch.Tensor)
    assert isinstance(data.edge_index, torch.Tensor)
    assert isinstance(data.batch, torch.Tensor)
    assert data.batch.max() == 1  # Should have exactly 2 graphs
    assert len(data.y) == 2  # Should have 2 labels (one per graph)
    assert len(data.labels) == 6  # Should have 6 nodes
    assert (data.batch == 0).sum() == 3  # 3 nodes in first graph
    assert (data.batch == 1).sum() == 3  # 3 nodes in second graph


def test_train_model_all_modes(mode, expected_metrics, mock_model, mock_dataloader):
    # Configure based on mode
    if mode == 'regression':
        criterion = nn.MSELoss().to(device)
        optimizer = torch.optim.Adam(mock_model.parameters(), lr=0.1)
    elif mode == 'classification':
        criterion = nn.CrossEntropyLoss().to(device)
        optimizer = SAM(mock_model.parameters(), torch.optim.SGD, lr=0.1)
    else:  # multilabel
        criterion = nn.BCEWithLogitsLoss().to(device)
        optimizer = SAM(mock_model.parameters(), torch.optim.SGD, lr=0.1)
    base_scheduler = torch.optim.lr_scheduler.StepLR(
        optimizer.base_optimizer if isinstance(optimizer, SAM) else optimizer,
        step_size=1
    )
    scheduler = WarmupScheduler(optimizer, base_scheduler, 5, mode in {'multiclass', 'multilabel'})
    # Run training
    _, metrics = train_model(
        mock_model,
        mock_dataloader,
        criterion,
        optimizer,
        scheduler,
        num_epochs=2,
        mode=mode,
        mode2='multi' if mode != 'regression' else 'binary',
        return_metrics=True
    )
    # Verify metrics structure
    assert isinstance(metrics, dict)
    assert 'train' in metrics and 'val' in metrics
    for phase in ['train', 'val']:
        assert all(key in metrics[phase] for key in expected_metrics)
        for metric in metrics[phase].values():
            assert len(metric) == 2  # Two epochs
            assert all(isinstance(v, float) for v in metric)
    _ = train_model(
        mock_model,
        mock_dataloader,
        criterion,
        optimizer,
        scheduler,
        num_epochs=2,
        mode=mode,
        mode2='multi' if mode != 'regression' else 'binary',
        return_metrics=False
    )
    if mode == 'classification':  # training_setup's mode names are accepted too
        _, metrics = train_model(mock_model, mock_dataloader, criterion, optimizer, scheduler, num_epochs = 1, mode = 'multiclass', return_metrics = True)
        assert all(key in metrics['val'] for key in expected_metrics)


def test_train_model_plotting(mode, mock_model, mock_dataloader, mock_show):
    if mode == "classification":
        criterion = nn.CrossEntropyLoss()
        optimizer = SAM(mock_model.parameters(), torch.optim.SGD, lr=0.1, alpha=0.1)
        scheduler = torch.optim.lr_scheduler.StepLR(
            optimizer.base_optimizer,
            step_size=1
        )
        # Run training
        _ = train_model(
            mock_model,
            mock_dataloader,
            criterion,
            optimizer,
            scheduler,
            num_epochs=2,
            mode=mode,
            mode2='multi',
            return_metrics=False
        )
        mock_show.assert_called_once()  # without return_metrics, the validation loss and lead metric are plotted
        # an early stop ends training after the epoch that set it
        with patch.object(EarlyStopping, '__call__', lambda self, val_loss, model: setattr(self, 'early_stop', True)):
            _, metrics = train_model(mock_model, mock_dataloader, criterion, optimizer, scheduler, num_epochs = 5, mode = mode, return_metrics = True)
        assert len(metrics['val']['loss']) == 1


def test_hetero_collate_coverage():
  with pytest.raises(ValueError):
    hetero_collate(None)
  class D:
    def __init__(self, kv):
      self.kv = kv
    def __getitem__(self, k):
      if k in ["atoms","bonds","monosacchs"] or isinstance(k,tuple): 
        return Mock(num_nodes=1,x=torch.tensor([[1]]),edge_index=torch.tensor([[],[]]),edge_attr=torch.tensor([1]))
      return self.kv.get(k, torch.tensor([[1]]))
  hetero_collate([[D({"k1":torch.tensor([[1,2]]),"k2":torch.tensor([[1],[2]])})]])
  hetero_collate([D({"y":torch.tensor([[1,2]]),"ID":torch.tensor([[1],[2]])}), D({"y":torch.tensor([[3,4]]),"ID":torch.tensor([[3],[4]])})])
  with pytest.raises(ValueError):
    hetero_collate([D({"y":torch.tensor([[1,2]])}), D({"y":torch.tensor([[3,4,5],[6,7,8]])})])


@pytest.mark.parametrize("class_mode", ["binary", "multi"])
def test_gifflar(class_mode):
    from sklearn.model_selection import train_test_split
    BATCH_SIZE = 8
    NUM_WORKERS = 0
    if class_mode == "binary":
        df = df_glycan[df_glycan["glycan_type"].isin(["O", "free"])][["glycan", "glycan_type"]]
        df["label"] = df["glycan_type"].apply(lambda x: 0 if x == "O" else 1)
    else:
        df = df_glycan[df_glycan["glycan_type"].isin(["N", "O", "free"])][["glycan", "glycan_type"]]
        df["label"] = df["glycan_type"].apply(lambda x: 0 if x == "N" else 1 if x == "O" else 2)
    train, test = [], []
    valid_samples = []
    for i, (_, row) in enumerate(df.groupby("label").sample(100 // df["label"].nunique(), random_state=42).iterrows()):
      try:
        d = iupac2mol(row["glycan"])
      except Exception as e:
        continue
      if d is None:
        continue
      d["y"] = torch.tensor([row["label"]], dtype=torch.float)
      d["ID"] = i
      d["label_for_split"] = row["label"]
      valid_samples.append(d)
    train, test = train_test_split(valid_samples, test_size=0.2, random_state=42, stratify=[d["label_for_split"] for d in valid_samples])
    for d in train + test:
      del d["label_for_split"]
    train_dl = DataLoader(
        HeteroDataset(train),
        batch_size=BATCH_SIZE,
        shuffle=True,
        collate_fn=hetero_collate, # type: ignore
        num_workers=NUM_WORKERS,
        persistent_workers=False,
        drop_last=len(train) % BATCH_SIZE == 1
    )
    test_dl = DataLoader(
        HeteroDataset(test),
        batch_size=BATCH_SIZE,
        shuffle=False,
        collate_fn=hetero_collate, # type: ignore
        num_workers=NUM_WORKERS,
        persistent_workers=False,
        drop_last=len(test) % BATCH_SIZE == 1,
    )
    model = prep_model("GIFFLAR", num_classes=1 if class_mode == "binary" else 3, trained=False)
    optim = torch.optim.Adam(model.parameters())
    batch = next(iter(train_dl))
    assert batch is not None
    assert hasattr(batch, 'x_dict')
    assert hasattr(batch, 'edge_index_dict')
    out = train_model(
        model,
        {"train": train_dl, "val": test_dl},
        criterion=torch.nn.BCEWithLogitsLoss() if class_mode == "binary" else torch.nn.CrossEntropyLoss(),
        optimizer=optim,
        scheduler=ReduceLROnPlateau(optim, mode='min', patience=5, factor=0.5),
        num_epochs=2,
        mode='classification',
        mode2=class_mode,
        return_metrics=False,
    )
    assert out is not None


@pytest.fixture
def motif_abundances():
    motifs = ['GalNAc', 'Gal(b1-3)GalNAc', 'Oglycan_core1', 'Neu5Ac']
    return pd.DataFrame(
        [[40.0, 42.0, 38.0, 41.0], [20.0, 21.0, 19.0, 20.5], [12.0, 13.0, 11.0, 12.5], [8.0, 7.0, 9.0, 8.5]],
        index = motifs, columns = ['s1', 's2', 's3', 's4'])


def test_get_motif_dag_orientation_and_acyclicity(motif_abundances):
    dag = get_motif_dag(motif_abundances.index.tolist(), abundances = motif_abundances)
    assert nx.is_directed_acyclic_graph(dag)
    assert dag.has_edge('GalNAc', 'Gal(b1-3)GalNAc')  # parent is the substructure
    assert not dag.has_edge('Gal(b1-3)GalNAc', 'GalNAc')
    assert nx.has_path(dag, 'GalNAc', 'Oglycan_core1')
    assert not dag.has_edge('GalNAc', 'Oglycan_core1')  # transitively reduced


def test_get_motif_dag_abundance_dominance_prefilter(motif_abundances):
    violated = motif_abundances.copy()
    violated.loc['GalNAc', 's1'] = 1.0  # parent can no longer dominate its child in every sample
    dag = get_motif_dag(violated.index.tolist(), abundances = violated)
    assert not dag.has_edge('GalNAc', 'Gal(b1-3)GalNAc')


def test_get_motif_dag_wildcard_is_the_ancestor():
    motifs = ['Neu5Ac(a2-3/6)Gal', 'Neu5Ac(a2-3)Gal']
    dag = get_motif_dag(motifs)
    assert dag.has_edge('Neu5Ac(a2-3/6)Gal', 'Neu5Ac(a2-3)Gal')  # ambiguous label matches strictly more structures
    assert nx.is_directed_acyclic_graph(dag)
    # A glyco-regex motif stands in for the backbone every match must contain, so it can be a descendant but never an ancestor
    dag = get_motif_dag(['high_mannose', 'Nglycan_complex', 'Man(b1-4)GlcNAc(b1-4)GlcNAc', 'GlcNAc(b1-4)GlcNAc'])
    assert dag.has_edge('Man(b1-4)GlcNAc(b1-4)GlcNAc', 'high_mannose')
    assert dag.has_edge('Man(b1-4)GlcNAc(b1-4)GlcNAc', 'Nglycan_complex')
    assert dag.out_degree('high_mannose') == 0 and nx.is_directed_acyclic_graph(dag)


def test_quantify_dag_steps(motif_abundances):
    R = quantify_dag_steps(motif_abundances)
    A = motif_abundances + 0.65 * 7.0
    assert list(R.columns) == list(motif_abundances.columns)
    # a child is its log2 yield on its tightest parent, a root its log2 share of the sample total
    assert np.allclose(R.loc['Gal(b1-3)GalNAc'], np.log2(A.loc['Gal(b1-3)GalNAc'] / A.loc['GalNAc']))
    assert np.allclose(R.loc['GalNAc'], np.log2(A.loc['GalNAc'] / motif_abundances.sum(axis = 0)))
    assert np.allclose(quantify_dag_steps(motif_abundances * 10), R)  # scale-free
    traced = pd.concat([motif_abundances, pd.DataFrame([[0.0, 0.01, 0.0, 0.0]], index = ['Fuc'], columns = motif_abundances.columns)])
    assert 'Fuc' not in quantify_dag_steps(traced).index  # trace motifs never enter the DAG
    assert quantify_dag_steps(traced, verbose = True).equals(quantify_dag_steps(traced))  # verbose only reports, it never changes the result


def test_get_motif_dag_ignores_non_structural_features(motif_abundances):
    labels = motif_abundances.index.tolist() + ['Nr_of_branches', 'Molecular_weight']
    dag = get_motif_dag(labels)
    assert dag.degree(
        'Nr_of_branches') == 0 if 'Nr_of_branches' in dag else True  # non-structural features never gain containment edges
    assert dag.degree('Molecular_weight') == 0 if 'Molecular_weight' in dag else True
    assert dag.has_edge('GalNAc', 'Gal(b1-3)GalNAc')
    assert 'r[Fuc]{,1}' not in get_motif_dag(motif_abundances.index.tolist() + ['r[Fuc]{,1}'])  # an optional chunk is no structure every match contains


@pytest.fixture
def composition_abundances():
    idx = ['P1_100_H3N2', 'P1_100_H4N2', 'P1_100_H5N2', 'P1_100_H5N4F1']
    # H5N4F1 contains H5N2 component-wise but is more abundant than it, so containment is impossible and the prefilter must reject it
    return pd.DataFrame([[50.0, 52.0], [30.0, 31.0], [18.0, 19.0], [25.0, 26.0]], index = idx, columns = ['a', 'b'])


def test_get_composition_dag_componentwise_containment(composition_abundances):
    dag = get_composition_dag(composition_abundances.index.tolist(), abundances = composition_abundances)
    assert nx.is_directed_acyclic_graph(dag)
    assert dag.has_edge('P1_100_H3N2', 'P1_100_H4N2')
    assert nx.has_path(dag, 'P1_100_H3N2', 'P1_100_H5N2')
    assert not dag.has_edge('P1_100_H3N2', 'P1_100_H5N2')  # transitively reduced
    assert not dag.has_edge('P1_100_H5N2',
                            'P1_100_H5N4F1')  # abundance dominance is violated, so containment is impossible


def test_get_composition_dag_equal_compositions_stay_acyclic():
    idx = ['P1_1_H5N4', 'P2_9_H5N4', 'P3_3_H5N2']
    dag = get_composition_dag(idx)
    assert nx.is_directed_acyclic_graph(dag)
    assert dag.number_of_nodes() == 3


def test_get_composition_dag_skips_unparseable_labels():
    dag = get_composition_dag(['Gal(b1-4)GlcNAc', 'Neu5Ac(a2-3)Gal'])
    assert dag.number_of_edges() == 0
    dag = get_composition_dag(['P1_1_Gal(b1-4)GlcNAc', 'P1_1_Neu5Ac(a2-3)Gal(b1-4)GlcNAc', 'P1_1_Hex2HexNAc1', 'P1_1_Kdo(a2-4)Kdo', 'P1_1_Xyzzy(b1-4)Gal'])
    assert set(dag) == {'P1_1_Gal(b1-4)GlcNAc', 'P1_1_Neu5Ac(a2-3)Gal(b1-4)GlcNAc', 'P1_1_Hex2HexNAc1'}  # no composition to place Kdo or an unknown residue by
    assert dag.has_edge('P1_1_Gal(b1-4)GlcNAc', 'P1_1_Neu5Ac(a2-3)Gal(b1-4)GlcNAc') and dag.has_edge('P1_1_Gal(b1-4)GlcNAc', 'P1_1_Hex2HexNAc1')


def test_select_grouping_uses_the_dag(motif_abundances):
    dag = get_motif_dag(motif_abundances.index.tolist(), abundances = motif_abundances)
    glycans = motif_abundances.index.tolist()
    pvals = [0.01, 0.02, 0.03, 0.04]
    groups, pval_groups = select_grouping(motif_abundances, motif_abundances, glycans, pvals, grouped_BH = True,
                                          dag = dag)
    assert set(groups) == set(pval_groups)
    assert sum(len(v) for v in groups.values()) == len(glycans)


@pytest.fixture(scope = 'module')
def bcc_result():
    return get_differential_expression(glycomics_data_loader.human_skin_O_PMC5871710_BCC, motifs = True,
                                       random_state = 42)


def test_decomposition_columns_are_returned(bcc_result):
    for col in ['Explained by', 'Redistribution p-val', 'Residual p-val', 'Residual effect size']:
        assert col in bcc_result.columns
    assert bcc_result['Redistribution p-val'].notna().any()


def test_purely_inherited_parents_have_a_null_residual(bcc_result):
    inherited = bcc_result[bcc_result['Own share'] == 0]
    assert len(inherited) > 0
    assert inherited[['Residual p-val', 'Residual effect size']].isna().all().all()  # no own context, so nothing to test and no place in the residual family
    assert (inherited['Explained by'].str.len() > 0).all()  # a parent with no residual is fully explained by its children
    assert not inherited['Explained by'].str.contains(r'\bown \(').any()


def test_leaf_motifs_get_no_decomposition(bcc_result):
    leaves = bcc_result[bcc_result['Explained by'] == '']
    assert leaves['Redistribution p-val'].isna().all()
    assert leaves['Residual p-val'].isna().all()


def test_balances_are_invariant_to_per_sample_scaling(motif_abundances):
    # The reference-free claim is about the balance statistic given an abundance table, not about the upstream winsorization and imputation
    parent, kids = 'GalNAc', ['Gal(b1-3)GalNAc']

    def balances(frame):
        resid = frame.loc[parent] - frame.loc[kids].sum(axis = 0)
        parts = pd.DataFrame(np.vstack([frame.loc[kids].values, resid.clip(lower = 0).values]), columns = frame.columns)
        bal = np.log2(parts + 0.0000001)
        return (bal.iloc[1:] - bal.iloc[0]).values

    rng = np.random.default_rng(0)
    scaled = motif_abundances * rng.uniform(0.5, 2.0, motif_abundances.shape[1])
    assert np.allclose(balances(motif_abundances), balances(scaled), atol = 1e-6)


def test_redistribution_is_invariant_to_renormalization():
    df = glycomics_data_loader.human_skin_O_PMC5871710_BCC
    base = get_differential_expression(df, motifs = True, impute = False, random_state = 42)
    scaled = df.copy()
    scaled[scaled.columns[1:]] = scaled[scaled.columns[
        1:]] * 7.0  # a single global constant survives winsorization and must cancel
    out = get_differential_expression(scaled, motifs = True, impute = False, random_state = 42)
    a = base.set_index('Glycan')['Redistribution p-val'].dropna()
    b = out.set_index('Glycan')['Redistribution p-val'].dropna()
    shared = a.index.intersection(b.index)
    assert len(shared) > 0
    assert np.allclose(a[shared].values, b[shared].values, atol = 1e-8)


def test_glycoproteomics_single_glycoform_sites():
    df = pd.DataFrame({'ID': ['P1_10_H1N1', 'P2_20_H2N2', 'P3_5_H1N1'], 'A1': [1.0, 2.0, 1.0], 'A2': [1.5, 2.5, 2.0], 'B1': [3.0, 1.0, 1.2], 'B2': [2.0, 1.5, 0.8]})
    with pytest.raises(ValueError, match = 'No glycosite'):
        get_differential_expression(df, group1 = ['A1', 'A2'], group2 = ['B1', 'B2'], glycoproteomics = True)


def test_glycoproteomics_decomposition_is_reachable():
    df = glycoproteomics_data_loader.human_milk_N_PMID34087070
    with warnings.catch_warnings(record = True) as caught:
        warnings.simplefilter("always")
        out = get_differential_expression(df, group1 = ['Colostrum1', 'Colostrum2', 'Colostrum3'],
                                          group2 = ['Mature1', 'Mature2', 'Mature3'], glycoproteomics = True,
                                          random_state = 42)
    # Structurally missing glycoforms must not reach a dense reduction: numpy and scipy signal that with a RuntimeWarning (SmallSampleWarning and ConstantInputWarning are subclasses) rather than an error, and the statistic silently comes back NaN
    assert not [w for w in caught if issubclass(w.category, RuntimeWarning)], [str(w.message) for w in caught if issubclass(w.category, RuntimeWarning)]
    assert 'Glycosite' in out.columns
    assert out[['corr p-val', 'Effect size']].notna().all().all()
    glycoforms = out.attrs['glycoforms']
    assert 'Redistribution p-val' in glycoforms.columns
    assert glycoforms['Redistribution p-val'].notna().any()
    assert glycoforms[['Mean abundance', 'Log2FC', 'p-val', 'corr p-val', 'corr Levene p-val', 'Effect size']].notna().all().all()
    # The decomposition is the point of the glycoproteomics path, so a wholesale NaN in either residual column is a regression even though every assert above still passes
    assert glycoforms['Residual p-val'].notna().sum() > 0.2 * len(glycoforms)
    assert glycoforms['Residual p-val'].notna().sum() == glycoforms['Residual effect size'].notna().sum()
    for col in ('p-val', 'corr p-val', 'corr Levene p-val', 'Equivalence p-val', 'Redistribution p-val', 'Residual p-val'):
        vals = glycoforms[col].dropna()
        assert ((vals > 0) & (vals <= 1)).all(), (col, vals.min(), vals.max())
    assert np.isfinite(glycoforms[['Effect size', 'Residual effect size']].dropna().to_numpy()).all()


def test_glycoproteomics_motifs_per_glycosite():
    df = pd.DataFrame({'ID': ['P1_10_Neu5Ac(a2-6)Gal(b1-4)GlcNAc(b1-2)Man(a1-3)[Gal(b1-4)GlcNAc(b1-2)Man(a1-6)]Man(b1-4)GlcNAc(b1-4)[Fuc(a1-6)]GlcNAc',
                              'P1_10_Gal(b1-4)GlcNAc(b1-2)Man(a1-3)[Gal(b1-4)GlcNAc(b1-2)Man(a1-6)]Man(b1-4)GlcNAc(b1-4)GlcNAc',
                              'A1AG1_HUMAN_33_Man(a1-3)[Man(a1-6)]Man(b1-4)GlcNAc(b1-4)GlcNAc'], 's1': [1.0, 2.0, 3.0], 's2': [np.nan, np.nan, 1.0]})
    q = quantify_motifs(df, feature_set = ['exhaustive', 'known'], remove_redundant = False)
    # motifs are summed per glycosite, never across sites, and a site never measured in a sample stays NaN instead of becoming 0
    assert q.loc['P1_10_Man', 's1'] == 9.0 and q.loc['A1AG1_HUMAN_33_Man'].tolist() == [9.0, 3.0]
    assert q.loc['P1_10_GlcNAc', 's1'] == 12.0 and np.isnan(q.loc['P1_10_GlcNAc', 's2'])
    # measured is decided per site: a measured site without a carrier of the motif has it at 0, not NaN
    q2 = quantify_motifs(pd.DataFrame({'ID': ['P1_10_H5N4', 'P1_10_H5N4F1', 'P1_10_H5N4A1'], 's1': [1.0, 2.0, 3.0], 's2': [1.0, 2.0, np.nan]}))
    assert q2.loc['P1_10_Neu5Ac'].tolist() == [3.0, 0.0] and q2.loc['P1_10_Hex', 's2'] == 15.0
    assert 'P1_10_core_fucose' in q.index and 'A1AG1_HUMAN_33_core_fucose' not in q.index
    dag = get_motif_dag(q.index.tolist())
    for site in ('P1_10', 'A1AG1_HUMAN_33'):  # each glycosite gets exactly the DAG of its own motifs, and containment never crosses glycosites
        own = [split_glycoform_id(m)[1] for m in q.index if split_glycoform_id(m)[0] == site]
        assert {(f'{site}_{p}', f'{site}_{c}') for p, c in get_motif_dag(own).edges()} == {e for e in dag.edges() if split_glycoform_id(e[0])[0] == site}
    assert all(split_glycoform_id(p)[0] == split_glycoform_id(c)[0] for p, c in dag.edges())
    # protein_site_composition glycoforms give per-site monosaccharide motifs, tested within each site
    gp = glycoproteomics_data_loader.human_serum_igg_liverdisease_N_PMID36879659
    out = get_differential_expression(gp, motifs = True, random_state = 42)
    assert 'Glycosite' in out.columns and sorted(out['Glycosite']) == ['P01857_180', 'P01859_176', 'P01860_227', 'P01861_177']
    motifs = out.attrs['glycoforms']
    assert set(motifs['Glycan']) >= {'P01857_180_Neu5Ac', 'P01857_180_Fuc'} and motifs[['p-val', 'corr p-val']].notna().all().all()  # (a composition's dHex is Fuc)


def test_glycanova_glycoproteomics_decomposition():
    df = glycoproteomics_data_loader.human_milk_N_PMID34087070
    with warnings.catch_warnings(record = True) as caught:
        warnings.simplefilter("always")
        out, _ = get_glycanova(df, groups = ['A', 'A', 'B', 'B', 'C', 'C'], glycoproteomics = True, posthoc = False,
                               random_state = 42)
    assert not [w for w in caught if issubclass(w.category, RuntimeWarning)], [str(w.message) for w in caught if issubclass(w.category, RuntimeWarning)]
    assert 'Redistribution p-val' in out.columns
    assert out['Redistribution p-val'].notna().any()
    # The ANOVA path meets the same missingness as the two-group one, so its columns have to survive it too
    assert out[['F statistic', 'p-val', 'corr p-val', 'Effect size']].notna().all().all()
    assert out['Residual p-val'].notna().sum() == out['Residual effect size'].notna().sum() > 0
    for col in ('p-val', 'corr p-val', 'Redistribution p-val', 'Residual p-val'):
        vals = out[col].dropna()
        assert ((vals > 0) & (vals <= 1)).all(), (col, vals.min(), vals.max())


def test_sequence_analysis_gets_no_decomposition_columns():
    out = get_differential_expression(glycomics_data_loader.human_skin_O_PMC5871710_BCC, motifs = False,
                                      random_state = 42)
    assert 'Redistribution p-val' not in out.columns


def test_scale_uncertainty_is_a_variance_and_takes_no_draw():
    from scipy.stats import t as t_dist
    from glycowork.glycan_data.stats import dag_neighbors, moderated_variance
    glycans = ['Gal(b1-3)GalNAc', 'Neu5Ac(a2-3)Gal(b1-3)GalNAc', 'Gal(b1-3)[Neu5Ac(a2-6)]GalNAc', 'Neu5Ac(a2-3)Gal(b1-3)[Neu5Ac(a2-6)]GalNAc', 'Gal(b1-3)[Gal(b1-4)GlcNAc(b1-6)]GalNAc', 'Neu5Ac(a2-3)Gal(b1-3)[Neu5Ac(a2-3)Gal(b1-4)GlcNAc(b1-6)]GalNAc']
    values = [[16, 19, 16, 18, 19, 21, 19, 21], [23, 23, 22, 21, 9, 10, 8, 8], [13, 12, 11, 0, 15, 16, 16, 14], [14, 13, 15, 13, 22, 20, 21, 22], [14, 14, 15, 16, 22, 22, 24, 24], [20, 19, 21, 21, 13, 11, 12, 11]]
    samples = ['a1', 'a2', 'a3', 'a4', 'b1', 'b2', 'b3', 'b4']
    df = pd.DataFrame(values, columns = samples).assign(glycan = glycans)[['glycan'] + samples]
    g1, g2, groups = samples[:4], samples[4:], ['a', 'a', 'a', 'b', 'b', 'b', 'c', 'c']
    # the seed no longer matters: not in the transform, the imputation, or a default run
    for kwargs in ({'motifs': True}, {'motifs': False}, {'motifs': True, 'transform': 'ALR'}, {'motifs': True, 'moderate_variance': False}):
        base = get_differential_expression(df.copy(), group1 = g1, group2 = g2, random_state = 0, **kwargs)
        pd.testing.assert_frame_equal(base, get_differential_expression(df.copy(), group1 = g1, group2 = g2, random_state = 7, **kwargs))
        pd.testing.assert_frame_equal(base, get_differential_expression(df.copy(), group1 = g1, group2 = g2, **kwargs))
    pd.testing.assert_frame_equal(get_glycanova(df.copy(), groups = groups, motifs = True, posthoc = False, random_state = 0)[0], get_glycanova(df.copy(), groups = groups, motifs = True, posthoc = False, random_state = 7)[0])
    assert impute_biosynthetic(df[samples].astype(float), glycans = glycans, random_state = 0).equals(impute_biosynthetic(df[samples].astype(float), glycans = glycans, random_state = 7))
    # gamma leaves the change alone and widens the test by exactly its variance
    wide, narrow = [get_differential_expression(df.copy(), group1 = g1, group2 = g2, motifs = True, gamma = g, random_state = 0).set_index('Glycan') for g in (0.5, 0)]
    assert np.allclose(wide['Log2FC'], narrow['Log2FC'].reindex(wide.index))
    tested = wide['p-val'] < 1
    assert (wide.loc[tested, 'p-val'] > narrow['p-val'].reindex(wide.index)[tested]).all()
    trans, org = preprocess_data(df.copy(), group1 = g1, group2 = g2, motifs = True, random_state = 0)[:2]
    assert org.attrs['scale_var'] == 0.07 ** 2 and trans.equals(preprocess_data(df.copy(), group1 = g1, group2 = g2, motifs = True, gamma = 0.7, random_state = 3)[0])
    A, B = trans[g1].to_numpy(), trans[g2].to_numpy()
    s2, dfp = moderated_variance((3 * A.var(axis = 1, ddof = 1) + 3 * B.var(axis = 1, ddof = 1)) / 6, df_resid = np.full(len(trans), 6.0), neighbors = dag_neighbors(trans.index.tolist(), org.attrs['motif_dag']))
    expected = 2 * t_dist.sf(np.abs(B.mean(axis = 1) - A.mean(axis = 1)) / np.sqrt((s2 + 0.07 ** 2) * 0.5), dfp)
    res = get_differential_expression(df.copy(), group1 = g1, group2 = g2, motifs = True, random_state = 0).set_index('Glycan')
    live = res['p-val'].reindex(trans.index).to_numpy() < 1
    assert np.allclose(expected[live], res['p-val'].reindex(trans.index).to_numpy()[live])
    # written out, Welch's tests are scipy's as the scale uncertainty vanishes
    for paired in (False, True):
        tiny, none = [get_differential_expression(df.copy(), group1 = g1, group2 = g2, motifs = True, moderate_variance = False, paired = paired, gamma = g, random_state = 0).set_index('Glycan')['p-val'] for g in (1e-9, 0)]
        assert np.allclose(tiny, none.reindex(tiny.index))
    tiny, none = [get_glycanova(df.copy(), groups = groups, motifs = True, moderate_variance = False, posthoc = False, gamma = g, random_state = 0)[0].set_index('Glycan')['p-val'] for g in (1e-9, 0)]
    assert np.allclose(tiny.dropna(), none.reindex(tiny.index).dropna())
    # an informed scale survives gamma = 0
    frame = df.set_index('glycan').astype(float) + 1
    scaled = clr_transformation(frame, g1, g2, gamma = 0, custom_scale = 2.0)
    assert np.allclose(scaled[g2], np.log2(frame[g2]) + 1) and np.allclose(scaled[g1], np.log2(frame[g1]))


def test_constant_motifs_get_no_marginal_test():
    glycans = ['Gal(b1-3)GalNAc', 'Neu5Ac(a2-3)Gal(b1-3)GalNAc', 'Gal(b1-3)[Neu5Ac(a2-6)]GalNAc', 'Neu5Ac(a2-3)Gal(b1-3)[Neu5Ac(a2-6)]GalNAc', 'Gal(b1-3)[Gal(b1-4)GlcNAc(b1-6)]GalNAc', 'Neu5Ac(a2-3)Gal(b1-3)[Neu5Ac(a2-3)Gal(b1-4)GlcNAc(b1-6)]GalNAc']
    values = [[16, 19, 16, 18, 19, 21, 19, 21], [23, 23, 22, 21, 9, 10, 8, 8], [13, 12, 11, 11, 15, 16, 16, 14], [14, 13, 15, 13, 22, 20, 21, 22], [14, 14, 15, 16, 22, 22, 24, 24], [20, 19, 21, 21, 13, 11, 12, 11]]
    samples = ['a1', 'a2', 'a3', 'a4', 'b1', 'b2', 'b3', 'b4']
    df = pd.DataFrame(values, columns = samples).assign(glycan = glycans)[['glycan'] + samples]
    res = get_differential_expression(df.copy(), group1 = samples[:4], group2 = samples[4:], motifs = True, random_state = 0).set_index('Glycan')
    const = res.loc['Gal(b1-3)GalNAc']
    assert const['Log2FC'] == 0 and const['p-val'] == 1 and const['corr p-val'] == 1 and not const['significant'] and const['Effect size'] == 0
    assert np.isfinite(const['Redistribution p-val'])  # it stays a parent, split into core 1 and core 2
    tested = res.drop('Gal(b1-3)GalNAc')
    assert np.allclose(tested['corr p-val'], correct_multiple_testing(tested['p-val'].tolist(), res.attrs['alpha'])[0])
    assert res.loc['Neu5Ac', 'significant']  # the other motifs keep their reference
    groups = ['a', 'a', 'a', 'b', 'b', 'b', 'c', 'c']
    anova = get_glycanova(df.copy(), groups = groups, motifs = True, posthoc = False, random_state = 0)[0].set_index('Glycan')
    assert anova.loc['Gal(b1-3)GalNAc', 'p-val'] == 1 and anova.loc['Gal(b1-3)GalNAc', 'F statistic'] == 0 and not anova.loc['Gal(b1-3)GalNAc', 'significant'] and np.isfinite(anova.loc['Gal(b1-3)GalNAc', 'Redistribution p-val'])
    timed = df.copy().set_axis(['glycan'] + [f'T{i}_h{i}_r1' for i in range(8)], axis = 1)
    trend = get_time_series(timed, motifs = True, random_state = 0)
    assert 'Gal(b1-3)GalNAc' not in set(trend['Glycan']) and 'Neu5Ac' in set(trend['Glycan'])
    jtk = get_jtk(df.copy(), timepoints = 4, interval = 6, periods = [24], motifs = True, random_state = 0)
    assert 'Gal(b1-3)GalNAc' not in set(jtk['Molecule_Name']) and 'Neu5Ac' in set(jtk['Molecule_Name'])
    cosinor = get_cosinor(df.copy(), timepoints = 8, interval = 3, periods = [24], motifs = True, random_state = 0)
    assert 'Gal(b1-3)GalNAc' not in set(cosinor['Molecule_Name'])
    sites = [f'P1_{s}_{g}' for s in (10, 20) for g in ['Gal(b1-3)GalNAc', 'Neu5Ac(a2-3)Gal(b1-3)GalNAc', 'Gal(b1-3)[Neu5Ac(a2-6)]GalNAc']]
    gp = pd.DataFrame(np.array([[30, 32, 31, 33, 12, 13, 11, 12], [40, 41, 39, 40, 60, 59, 62, 61], [30, 27, 30, 27, 28, 28, 27, 27]] * 2, dtype = float), columns = samples).assign(glycan = sites)[['glycan'] + samples]
    glycoforms = get_differential_expression(gp, group1 = samples[:4], group2 = samples[4:], motifs = True, glycoproteomics = True, random_state = 0).attrs['glycoforms'].set_index('Glycan')
    assert glycoforms.loc['P1_10_Oglycan_core1', 'p-val'] == 1 and glycoforms.loc['P1_10_Oglycan_core1', 'Log2FC'] == 0 and glycoforms.loc['P1_10_Neu5Ac(a2-3)Gal', 'significant']


def test_motif_correction_is_flat_unless_asked(bcc_result, capsys):
    tested = bcc_result[bcc_result['Log2FC'] != 0]
    assert np.allclose(tested['corr p-val'].values, correct_multiple_testing(tested['p-val'].tolist(), bcc_result.attrs['alpha'])[0])
    df = glycomics_data_loader.human_skin_O_PMC5871710_BCC
    grouped = get_differential_expression(df, motifs = True, grouped_BH = True, random_state = 42)
    assert 'by_motif_family' in capsys.readouterr().out
    assert set(grouped['Glycan']) == set(bcc_result['Glycan'])
    assert np.allclose(grouped.set_index('Glycan')['p-val'].sort_index(), bcc_result.set_index('Glycan')['p-val'].sort_index())  # the moderated test, with its containment neighborhood, does not depend on the correction
    assert 'moderated' in bcc_result.attrs['test']


def test_glycoproteomics_floors_stay_out_of_the_reference():
    df = glycoproteomics_data_loader.human_milk_N_PMID34087070
    shuffled = ['Colostrum1', 'Mature1', 'Mature2'], ['Colostrum2', 'Colostrum3', 'Mature3']
    tf, org = preprocess_data(df, *shuffled, experiment = 'diff', glycoproteomics = True, random_state = 1)[:2]
    assert len(org.attrs['absent']) > 0  # glycoforms without detection in a whole group get a detection test
    res = get_differential_expression(df, *shuffled, glycoproteomics = True, random_state = 1).attrs['glycoforms']
    assert res['significant'].mean() < 0.05  # a floor in the reference shifted its whole site, and about 80% of glycoforms were significant under shuffled labels
    floored = tf.index.isin(org.attrs['absent'].index)
    assert np.nanmedian(np.abs(tf[~floored].mean(axis = 1))) < 2


def test_get_motif_dag_carriers_refute_label_containment():
    motifs = ['Neu5Ac', 'Sia(a2-3)Gal', 'Neu5Ac(a2-3)Gal', 'Neu5Gc(a2-3)Gal']
    glycans = ['Neu5Ac(a2-3)Gal(b1-4)Glc', 'Neu5Gc(a2-3)Gal(b1-4)Glc']
    carriers = pd.DataFrame([[1, 1, 1, 0], [0, 1, 0, 1]], index = glycans, columns = motifs)
    assert get_motif_dag(motifs).has_edge('Neu5Ac', 'Sia(a2-3)Gal')  # node matching is symmetric for wildcards, so labels alone accept this
    dag = get_motif_dag(motifs, carriers = carriers)
    assert not nx.has_path(dag, 'Neu5Ac', 'Sia(a2-3)Gal')
    assert not nx.has_path(dag, 'Neu5Ac', 'Neu5Gc(a2-3)Gal')
    assert dag.has_edge('Sia(a2-3)Gal', 'Neu5Ac(a2-3)Gal') and dag.has_edge('Neu5Ac', 'Neu5Ac(a2-3)Gal')
    site = get_motif_dag([f'P12345_100_{m}' for m in motifs], carriers = carriers)  # per glycosite, the same carriers refute the same edges
    assert not nx.has_path(site, 'P12345_100_Neu5Ac', 'P12345_100_Sia(a2-3)Gal')


def test_get_motif_dag_carriers_keep_what_counts_would_lose():
    motifs = ['Man', 'GlcNAc(b1-2/4/6)Man']
    biantennary = 'GlcNAc(b1-2)[GlcNAc(b1-4)]Man(a1-3)Man(b1-4)GlcNAc'
    carriers = pd.DataFrame([[1, 2]], index = [biantennary], columns = motifs)  # one mannose carrying two GlcNAc branches: the child outnumbers its parent, which is still contained in it
    assert get_motif_dag(motifs, carriers = carriers).has_edge('Man', 'GlcNAc(b1-2/4/6)Man')
    unresolved = pd.DataFrame([[0, 1]], index = ['{GlcNAc(b1-2)}Man(a1-3)Man'], columns = motifs)
    assert get_motif_dag(motifs, carriers = pd.concat([carriers, unresolved])).has_edge('Man', 'GlcNAc(b1-2/4/6)Man')  # a floating residue cannot testify against an edge
    sulfated = ['GlcNAc6S', 'GlcNAc6S(b1-6)GalNAc']
    carriers = pd.DataFrame([[1, 1], [0, 1]], index = ['Gal(b1-3)GlcNAc6S(b1-6)GalNAc', 'Gal(b1-3)GlcNAcOS(b1-6)GalNAc'], columns = sulfated)
    assert get_motif_dag(sulfated, carriers = carriers).has_edge('GlcNAc6S', 'GlcNAc6S(b1-6)GalNAc')  # nor can a position wildcard, whose O matches the child but not the exact label


def test_get_motif_atoms_partition_overlapping_children():
    motifs = ['Neu5Ac', 'Neu5Ac(a2-3)Gal', 'Neu5Ac(a2-8)Neu5Ac']
    glycans = ['Neu5Ac(a2-8)Neu5Ac(a2-3)Gal(b1-4)Glc', 'Neu5Ac(a2-3)Gal(b1-4)Glc', 'Neu5Ac(a2-6)Gal(b1-4)Glc']
    counts = pd.DataFrame([[2, 1, 1], [1, 1, 0], [1, 0, 0]], index = glycans, columns = motifs)
    labels, m = get_motif_atoms(get_motif_dag(motifs, carriers = counts), counts)['Neu5Ac']
    atoms = dict(zip(labels, m))
    assert np.allclose(m.sum(axis = 0), counts['Neu5Ac'].values)  # atoms sum to the parent although the children overlap on the first glycan
    assert atoms[('Neu5Ac(a2-3)Gal', 'Neu5Ac(a2-8)Neu5Ac')].tolist() == [1, 0, 0]  # the inner sialic acid sits in both children
    assert atoms[('Neu5Ac(a2-8)Neu5Ac',)].tolist() == [1, 0, 0]  # the outer one only in the alpha2-8 child
    assert atoms[('Neu5Ac(a2-3)Gal',)].tolist() == [0, 1, 0]
    assert atoms[()].tolist() == [0, 0, 1]  # outside every child
    from glycowork.motif.annotate import _motif_occurrences
    assert len(_motif_occurrences('Gal(b1-4)GlcNAc(b1-3)Gal(b1-4)GlcNAc-ol', 'LacNAc_type2')) == 2  # a reducing-end alditol is located as annotate_dataset counts it


def test_get_motif_atoms_composition_rows_are_own_context():
    motifs = ['Hex', 'Gal']
    counts = pd.DataFrame([[2.0, 2.0], [2.0, 0.0]], index = ['Gal(b1-3)Gal', 'H2N2'], columns = motifs)
    labels, m = get_motif_atoms(get_motif_dag(motifs, carriers = counts), counts)['Hex']
    assert dict(zip(labels, m.tolist()))[()] == [0.0, 2.0]


def test_get_motif_atoms_fractional_children_leave_the_rest_own():
    motifs = ['Gal', 'Neu5Ac(a2-3)Gal']
    glycans = ['Neu5Ac(a2-3)Gal(b1-4)Glc', '{Neu5Ac(a2-3/6)}Gal(b1-4)Glc']
    counts = pd.DataFrame([[1.0, 1.0], [1.0, 0.5]], index = glycans, columns = motifs)
    labels, m = get_motif_atoms(get_motif_dag(motifs, carriers = counts), counts)['Gal']
    atoms = dict(zip(labels, m.tolist()))
    assert np.allclose(m.sum(axis = 0), counts['Gal'].values)
    assert atoms[('Neu5Ac(a2-3)Gal',)] == [1.0, 0.5]  # a floating sialic acid sits on the alpha2-3 position half the time
    assert atoms[()] == [0.0, 0.5]  # and leaves the galactose in its own context otherwise


def test_decomposition_untested_own_context_is_not_inherited():
    res = get_differential_expression(glycomics_data_loader.human_ovarian_O_PMC4468167, motifs = True, random_state = 42).set_index('Glycan')
    assert res.loc['GlcNAc(b1-3)Gal', 'Own share'] > 0.5 and res.loc['GlcNAc(b1-3)Gal', ['Residual p-val', 'Residual effect size']].isna().all()  # an own context too rare in one group to test is untested, not purely inherited
    inherited = res[res['Own share'] == 0]
    assert len(inherited) and inherited[['Residual p-val', 'Residual effect size']].isna().all().all()  # purely inherited means no own context in any sample, and no residual test
    tested = res['Residual p-val'].notna()
    assert res.loc[tested, 'Residual p-val'].between(0, 1).all() and res.loc[tested, 'Residual effect size'].notna().all()


def test_get_composition_atoms_partition_the_cumulative_abundance():
    glycoforms = ['P1_100_H3N2', 'P1_100_H4N2', 'P1_100_H3N3', 'P1_100_H4N3', 'P2_9_H3N2']
    dag = get_composition_dag(glycoforms)
    labels, members = get_composition_atoms(dag)['P1_100_H3N2']
    atoms = dict(zip(labels, members))
    assert atoms[()] == ['P1_100_H3N2']  # a parent's own part is its measured glycoform
    assert sorted(atoms[max(labels, key = len)]) == ['P1_100_H4N3']  # above both children
    assert sorted(g for v in members for g in v) == sorted(glycoforms[:4])  # another glycosite never enters


def test_motif_parts_sum_to_the_parent():
    df = glycomics_data_loader.human_skin_O_PMC5871710_BCC
    org = preprocess_data(df, group1 = list(df.group1), group2 = list(df.group2), experiment = 'diff', motifs = True, paired = df.paired, random_state = 42)[1]
    parts = org.attrs['motif_parts']
    assert len(parts) > 0
    for p, (labels, m) in parts.items():
        assert len(labels) == len(m) and np.allclose(m.sum(axis = 0), org.loc[p].values)


def test_glycoform_decomposition_holds_under_shuffled_labels():
    df = glycoproteomics_data_loader.human_hek293_stt3_N_PMID36139350
    labels = [g for g, v in df.groups.mapping.items() for _ in v]
    alpha = get_alphaN(len(labels))
    true = get_glycanova(df, groups = labels, posthoc = False, random_state = 0)[0]
    shuffled = get_glycanova(df, groups = list(np.random.default_rng(2000).permutation(labels)), posthoc = False, random_state = 0)[0]
    assert (true['Redistribution p-val'] < alpha).sum() > 10 and (true['Residual p-val'] < alpha).sum() > 10  # the knockouts move glycoforms between their contexts
    assert (shuffled['Redistribution p-val'] < alpha).sum() == 0 and (shuffled['Residual p-val'] < alpha).sum() == 0  # parts of imputed glycoforms gave 1,138 and 300 here


def test_decomposition_reports_absolute_shares(bcc_result):
    parents = bcc_result[bcc_result['Explained by'] != '']
    assert parents['Own share'].between(0, 1).all()
    assert (parents['Share shift'] >= 0).all()
    first = parents['Explained by'].str.extract(r'^[^,]*\(([+-][\d.]+) pp\)')[0].astype(float)
    assert np.allclose(first.abs(), parents['Share shift'], atol = 0.051, equal_nan = True)  # the first context named is the one whose share moved most
    assert ' & ' in parents.set_index('Glycan').loc['Gal', 'Explained by']  # galactoses sit in several children at once, a context of its own
    from glycowork.motif.analysis import _explained_by
    assert _explained_by(['A', 'A & B', 'own'], np.array([-3.0, 5.0, -2.0]), top = 2) == 'A & B (+5.0 pp), A (-3.0 pp), +1 more'  # with two groups the shifts sum to zero
    assert _explained_by(['A', 'own'], np.array([1.0, 4.0]), signed = False) == 'own (4.0 pp), A (1.0 pp)'
    assert _explained_by(['A', 'own'], np.array([1.0, -1.0]), top = 0) == '+2 more'
    from glycowork.motif.analysis import _parent_parts
    assert _parent_parts(np.ones(2), np.ones((2, 2)) / 4, None, ['P1_100_H4N2', 'P1_100_H3N3'])[2] == ['H4N2', 'H3N3']  # glycoforms of one site are named by their composition alone


def test_glycoproteomics_own_part_is_the_measured_glycoform():
    df = glycoproteomics_data_loader.human_milk_N_PMID34087070
    org = preprocess_data(df, group1 = ['Colostrum1', 'Colostrum2', 'Colostrum3'], group2 = ['Mature1', 'Mature2', 'Mature3'], experiment = 'diff', glycoproteomics = True, random_state = 42)[1]
    parts, dag = org.attrs['motif_parts'], org.attrs['motif_dag']
    seen = df.set_index(df.columns[0])[org.columns].fillna(0).gt(0).groupby(level = 0).any().reindex(org.index)
    values = org.where(seen)  # an imputed glycoform is no measurement, so it is in no part
    assert len(parts) > 0
    for p in list(parts)[:50]:
        labels, m = parts[p]
        assert np.allclose(m[labels.index(())], values.loc[p].values, equal_nan = True)
        site = ~np.isnan(org.loc[p].values)
        assert np.allclose(np.nansum(m, axis = 0)[site], np.nansum(values.loc[[p, *nx.descendants(dag, p)]].values, axis = 0)[site])


def test_redistribution_answers_with_more_parts_than_samples():
    rows = [f'Neu5Ac(a2-{k})Gal(b1-{j})GlcNAc' for k in (3, 6) for j in (3, 4)] + ['Neu5Ac(a2-8)Neu5Ac(a2-3)Gal(b1-4)GlcNAc', 'Neu5Ac(a2-8)Neu5Ac(a2-6)Gal(b1-4)GlcNAc', 'Gal(b1-3)GalNAc']
    vals = np.random.default_rng(0).lognormal(2, 0.3, (len(rows), 8))
    df = pd.DataFrame(vals, columns = [f'a{i}' for i in range(4)] + [f'b{i}' for i in range(4)]).assign(glycan = rows)
    df = df[['glycan', *[c for c in df.columns if c != 'glycan']]]
    res = get_differential_expression(df, group1 = [f'a{i}' for i in range(4)], group2 = [f'b{i}' for i in range(4)], motifs = True, min_samples = 0, random_state = 42)
    parents = res[res['Explained by'] != '']
    assert parents['Redistribution p-val'].notna().all()
    # paired, with more parts than pairs, sign flips of the paired log-ratio differences answer
    res = get_differential_expression(df, group1 = ['a0', 'a1', 'a2'], group2 = ['b0', 'b1', 'b2'], motifs = True, paired = True, min_samples = 0, random_state = 42)
    assert res.loc[res['Explained by'] != '', 'Redistribution p-val'].between(0, 1).all()


def test_glycodataframe_meta_helpers():
    df = GlycoDataFrame(pd.DataFrame({
        'glycan': ['Gal(b1-4)GlcNAc', 'Fuc(a1-2)Gal', 'Man(a1-3)Man'],
        'Species': [['Homo_sapiens', 'Mus_musculus'], ['Homo_sapiens'], 'Gallus_gallus'],
        'Order': [['Primates', 'Rodentia'], ['Primates'], 'Galliformes']}))
    assert df.meta_values('Species')['Homo_sapiens'] == 2
    assert len(df.meta_values('Species', top = 1)) == 1
    assert len(df.meta_filter(Species = lambda v: 'Mus' in v)) == 1
    assert len(df.meta_filter(Species = 'Gallus gallus')) == 1  # scalar entries skip the list-narrowing branch
    assert len(df.meta_filter(Species = 'Homo_sapiens', Order = 'Rodentia')) == 0  # aligned criteria must hold for the same record, and the human of row 0 is no rodent
    assert len(df.meta_filter(Species = 'Mus_musculus', Order = 'Rodentia')) == 1
    with pytest.raises(KeyError):
        df.meta_filter(NotAColumn = 'x')
    single = GlycoDataFrame(pd.DataFrame({'glycan': ['Gal'], 's1': [1.0]}), contrasts = {'s1': 'control'})
    assert single.group1.name == 'control' and single.group2.name == '' and list(single.group2) == []


def test_download_model():
    with patch.dict(sys.modules, {'huggingface_hub': None}):
        with pytest.raises(ImportError):
            download_model("does_not_exist.pkl")
    fake = MagicMock()
    fake.hf_hub_download.return_value = "/tmp/model.pkl"
    with patch.dict(sys.modules, {'huggingface_hub': fake}):
        assert download_model("glycan_representations.pkl") == "/tmp/model.pkl"


def test_stats_degenerate_inputs():
    assert get_alphaN(20, verbose = True) > 0
    assert pi0_tst(np.array([]), alpha = 0.05) == 1.0
    assert TST_grouped_benjamini_hochberg({'empty': []}, {'empty': []}, 0.05) == ({}, {})
    assert compare_inter_vs_intra_group(pd.DataFrame(), pd.DataFrame(), [], {}) == (0.0, 0.0)
    F, p = hotellings_t2(np.array([[1.0, 2.0], [3.0, 4.0]]), np.array([[1.0, 2.0], [3.0, 4.0]]), paired = True)
    assert F == 0 and p == 1.0


def test_graph_edge_cases():
    assert glycan_to_nxGraph('Gal(b1-4)Glc', libr = dict(lib)).number_of_nodes() == 3
    with pytest.raises(Exception):
        glycan_to_nxGraph('a=b')
    negation_match = categorical_node_match_wildcard('string_labels', 'unknown', {}, 'termini', 'flexible')
    assert negation_match({'string_labels': 'Gal'}, {'string_labels': '!Fuc'})
    assert not negation_match({'string_labels': 'Fuc'}, {'string_labels': '!Fuc'})
    with pytest.raises(ValueError):
        subgraph_isomorphism_with_negation('Gal(b1-4)GlcNAc', '!Fuc')
    assert try_string_conversion('Gal(b1-4)Glc') == 'Gal(b1-4)Glc'
    assert try_string_conversion(nx.DiGraph()) is None
    assert largest_subgraph('Gal', 'Fuc') == ''


def test_tokenization_edge_cases():
    assert structure_to_basic('Gal(b1-4)Glc-ol') == structure_to_basic('Gal(b1-4)Glc')
    assert mz_to_structures([1000.0], 'nonsense').empty


def test_looks_like_linearcode():
    assert not looks_like_linearcode('Ma3#Mb4GN')  # illegal character
    assert not looks_like_linearcode('Ma3(Mb4GN') and not looks_like_linearcode('Ma3)Mb4GN(')  # unbalanced or misordered parentheses
    assert not looks_like_linearcode('FA2G2Ga2')  # a residue letter directly followed by a count is Oxford
    assert looks_like_linearcode('GN') and looks_like_linearcode('NNa') and not looks_like_linearcode('G')  # a lone two-letter residue code
    assert canonicalize_iupac('GN') == 'GlcNAc' and canonicalize_iupac('NJ') == 'Neu5Gc'
    assert all(looks_like_linearcode(g) for g in ("G[2NS,6S]a4I[2S]a4G[2NS]", "F'a3G", "A^b3A", "Ab4G#Cer", "ZNb4Mb4GN", "NG'a3A", "A[S]b4GN"))  # modifications at several or unknown positions, sigils, ceramides, HexNAc
    assert canonicalize_iupac("A[3S,6S]b4GN") == 'Gal3S6S(b1-4)GlcNAc' and canonicalize_iupac('G#Cer') == 'Glc1Cer'


def test_get_insight_fallbacks(capsys):
    get_insight('Gal(b1-?)GlcNAc(b1-4)GlcNAc')  # not stored verbatim, but compare_glycans finds it
    capsys.readouterr()
    get_insight('Api(b1-4)Api(b1-4)Api(b1-4)Api')
    assert "double-check" in capsys.readouterr().out
    # Other notations are canonicalized first; before, IUPAC-extended LNnT was 'not in our database'
    get_insight('Galb1-4GlcNAcb1-3Galb1-4Glc')
    assert "G58896AZ" in capsys.readouterr().out
    with pytest.raises(TypeError, match = 'one glycan as a string'):
        get_insight({'Hex': 2, 'HexNAc': 1})


def test_evolution_net_dic_lazy():
    assert isinstance(evolution_module.net_dic, dict)
    with pytest.raises(AttributeError):
        evolution_module.not_a_real_attribute
    df = pd.DataFrame({'Species': ['Species1'] * 2 + ['Species2'] * 2 + ['Species3'] * 2,
                       'Order': ['Order1'] * 4 + ['Order2'] * 2, 'glycan': ['Gal(b1-4)Glc-ol'] * 6})
    network_dic = {'Species1': nx.Graph([('Gal(b1-4)Glc-ol', 'GlcNAc(b1-3)Gal(b1-4)Glc-ol')]),
                   'Species2': nx.Graph([('Gal(b1-4)Glc-ol', 'Fuc(a1-2)Gal(b1-4)Glc-ol')])}
    assert list(check_conservation('Gal(b1-4)Glc-ol', df, network_dic, threshold = 1)) == ['Order1']  # Order2 has no networks
    assert check_conservation('Gal(b1-4)Glc-ol', df, None, threshold = 1) == {}  # falls back to the bundled networks


def test_analysis_edge_cases():
    df = pd.DataFrame({'glycan': ['Gal(b1-4)GlcNAc', 'Fuc(a1-2)Gal'], 'a': [1.0, 2.0], 'b': [2.0, 1.0]})
    assert preprocess_data(df, group1 = ['a', 'b'], group2 = None, experiment = "anova")[3] == []
    assert get_representative_substructures(pd.DataFrame({'motif': [], 'pval': [], 'corr_pval': []})) == []
    assert select_grouping(pd.DataFrame(np.ones((2, 4))), pd.DataFrame(np.ones((2, 4))),
                           ['Gal(b1-4)Glc', 'Fuc(a1-2)Gal'], [0.01, 0.4])[0] == {'group1': ['Gal(b1-4)Glc', 'Fuc(a1-2)Gal']}
    with pytest.raises(ValueError):
        get_glycanova(df, groups = ['a', 'b'])


def test_biosynthesis_weight_estimation():
    assert choose_path({1: 'a', 2: 'b', 3: 'c'}, [], {}, nb_intermediates = 0) == {}
    net = nx.DiGraph([('Glc', 'Gal(b1-4)Glc'), ('Gal(b1-4)Glc', 'Gal(b1-4)Gal(b1-4)Glc')])
    nx.set_node_attributes(net, {'Glc': 0.0, 'Gal(b1-4)Glc': 0.0, 'Gal(b1-4)Gal(b1-4)Glc': 0.0}, 'abundance')
    out = get_edge_weight_by_abundance(net, root = 'Glc')  # root abundance below 0.1 falls back to root_default
    assert out['Glc']['Gal(b1-4)Glc']['capacity'] == pytest.approx(np.sqrt(
        10 * 5))  # undetected intermediates are damped to half their neighbour, capacity is the geometric mean of both ends
    assert out['Gal(b1-4)Glc']['Gal(b1-4)Gal(b1-4)Glc']['capacity'] == pytest.approx(
        np.sqrt(5 * 2.5))  # damping compounds per hop away from observed data
    assert get_edge_weight_by_abundance(net, root = 'Glc', virtual_damping = 1.0)['Glc']['Gal(b1-4)Glc'][
               'capacity'] == pytest.approx(10.0)


def test_quantify_motifs_from_file(tmp_path):
    path = tmp_path / "abundances.csv"
    pd.DataFrame({'glycan': ['Gal(b1-4)GlcNAc', 'Fuc(a1-2)Gal(b1-4)GlcNAc'], 's1': [1.0, 2.0], 's2': [2.0, 1.0]}).to_csv(path, index = False)
    assert not quantify_motifs(str(path), feature_set = ['known']).empty
    assert get_size_branching_features(['Gal(b1-4)Glc', 'Gal(b1-3)Glc'], n_bins = 2).shape[0] == 2

def test_looks_like_oxford():
    for oxford in ['Bi', 'M5', 'Man-5', 'A2G2S2', 'FA2G2S(3,6)2', 'M9Glc', 'A2G2LacDiNAc1', 'A2[SO4-2]', 'A2G2(s)2']:
        assert looks_like_oxford(oxford)
    # Glycosphingolipid series shorthand is not Oxford
    for gsl in ['Neu5Ac-Fuc-nLc10Cer', 'Neu5Ac-nLc6Cer', 'GalNAc-Gb4Cer', 'nLc4Cer', 'Gb3Cer', 'iGb3Cer']:
        assert not looks_like_oxford(gsl)
    assert not looks_like_oxford('Fuc1Gal2')
    # A lone residue is not Oxford, whatever its substituents: 'Lac' and 'S6' are Oxford tokens, so GlcN3Lac raised an IndexError and GlcOS6S came back as a sialylated N-glycan
    for residue in ['GlcN3Lac', 'GalN3Lac', 'GlcNAc3Lac6Ac', 'GlcOS6S', 'GlcNAcOS6S', 'GlcA2NAc4S', 'GalN1PP4S', 'L-GalNAc4NAc']:
        assert not looks_like_oxford(residue) and canonicalize_iupac(residue) == residue
    assert canonicalize_iupac('D-GlcN3Lac') == 'GlcN3Lac'
    assert canonicalize_iupac('Glc3S6SN') == 'GlcN3S6S'  # an amine written last, as in the library's Glc2S6SN
    for name, canonical in {'GlcNAc6OS': 'GlcNAc6S', 'GlcNAc6SO3': 'GlcNAc6S', 'GlcNAc6SO4': 'GlcNAc6S', 'GlcNAc6OSO3H': 'GlcNAc6S', 'GlcNAc6OAc': 'GlcNAc6Ac', 'GlcNAc6OPO3': 'GlcNAc6P', 'GlcNAc3,6S': 'GlcNAc3S6S',
                            'GlcNAc3S,6S': 'GlcNAc3S6S', 'GlcANAc3S6S': 'GlcNAcA3S6S', 'D-GlcNAc6AEP': 'GlcNAc6AEP', 'D-Glc5CF': 'Glc5CF'}.items():
        assert not looks_like_oxford(name) and canonicalize_iupac(name) == canonical
    for name, canonical in {'Gal(b1-4)GlcNAc6SO3H': 'Gal(b1-4)GlcNAc6S', 'Gal3OS(b1-4)GlcNAc': 'Gal3S(b1-4)GlcNAc', 'Neu5Ac9OAc(a2-3)Gal': 'Neu5Ac9Ac(a2-3)Gal', 'Gal3,6S(b1-4)GlcNAc': 'Gal3S6S(b1-4)GlcNAc',
                            'Gal3SO4': 'Gal3S', 'Man6PO3': 'Man6P', 'Glc1OSer': 'Glc1OSer', 'Neu5Aca2,3Galb1,4GlcNAc6S': 'Neu5Ac(a2-3)Gal(b1-4)GlcNAc6S'}.items():
        assert canonicalize_iupac(name) == canonical  # SO3H was read as a thiol (6SH), and the O of an aglycone stays
    for name in ['Man9GlcNAc2', 'Man5GlcNAc2', 'M9Gluc1', 'M5A1G1S1', 'A2G2GalNAc1', 'FA2G2S(6)2']:
        assert looks_like_oxford(name)
    # HN-style compositions are not Oxford either: oxford_to_iupac cannot read Hex/HexNAc counts and returned the bare core for them
    for comp in ['H9N2', 'H3N3S1', 'H5N4F1A2']:
        assert not looks_like_oxford(comp) and canonicalize_iupac(comp) == comp
    assert canonicalize_iupac('Gal-Cer') == 'Gal1Cer'  # ceramide linker still resolves
    assert canonicalize_iupac('Gal(b1-4)Glc-Sp8') == 'Gal(b1-4)Glc'  # spacer trimming still works


def test_graph_to_string_ordering_and_dedup():
    g = 'Neu5Ac(a2-3)Gal(b1-4)GlcNAc(b1-2)Man(a1-3)[Gal(b1-4)GlcNAc(b1-2)Man(a1-6)]Man(b1-4)GlcNAc(b1-4)GlcNAc'
    assert graph_to_string(glycan_to_nxGraph(g), canonicalize = False, order_by = "length") == g
    special = 'Man(a1-3)[GlcNAc(b1-4)][Man(a1-6)]Man(b1-4)GlcNAc(b1-4)GlcNAc'
    assert graph_to_string(glycan_to_nxGraph(special), canonicalize = False, order_by = "linkage") == special
    # Wildcards force the all-pairs comparison instead of the canonical-string bucket shortcut
    assert deduplicate_glycans(['Gal(b1-4)Glc', 'Gal(b1-?)Glc', 'Gal(b1-4)Glc-ol']) == ['Gal(b1-4)Glc', 'Gal(b1-4)Glc-ol']
    # Here the canonical form is the second entry, so the first is the one dropped
    assert deduplicate_glycans(['Gal(b1-4)[Neu5Ac(a2-3)]GlcNAc', 'Neu5Ac(a2-3)[Gal(b1-4)]GlcNAc']) == ['Neu5Ac(a2-3)[Gal(b1-4)]GlcNAc']


def test_get_molecular_properties_mocked():
    hit, miss = MagicMock(), MagicMock()
    hit.cid, miss.cid = 123, None
    fake = MagicMock()
    fake.get_compounds.side_effect = [[miss], [hit], [hit]]  # first glycan misses, then the placeholder and the second glycan hit
    fake.compounds_to_frame.return_value = pd.DataFrame({'xlogp': [-4.0, -4.0], 'complexity': [382.0, 382.0]})
    with patch.dict(sys.modules, {'pubchempy': fake}):
        out = get_molecular_properties(['Gal(b1-4)Glc', 'Glc'], placeholder = True, verbose = True, pubchem = True)
        assert len(out) == 2 and 'xlogp' in out.columns
    broken = MagicMock()
    broken.get_compounds.side_effect = Exception('boom')
    broken.compounds_to_frame.side_effect = KeyError('xlogp')
    with patch.dict(sys.modules, {'pubchempy': broken}):
        assert not get_molecular_properties(['Gal(b1-4)Glc'], verbose = True, pubchem = True).empty  # the structural columns survive a failed request
    with patch.dict(sys.modules, {'pubchempy': None}):
        with pytest.raises(ImportError):
            get_molecular_properties(['Glc'], pubchem = True)
        assert not get_molecular_properties(['Glc']).empty  # nothing about the default path needs pubchempy


def test_analysis_filepath_and_contrast_branches(tmp_path):
    df = pd.DataFrame({'glycan': ['Gal(b1-4)GlcNAc', 'Man(a1-6)Man', 'Neu5Ac(a2-6)Gal', 'Fuc(a1-3)GlcNAc'],
                       'sample1': [100, 200, 150, 300], 'sample2': [110, 220, 140, 280], 'sample3': [120, 210, 160, 290],
                       'sample4': [500, 600, 450, 700], 'sample5': [480, 580, 470, 680], 'sample6': [520, 620, 430, 720]})
    gdf = GlycoDataFrame(df, contrasts = {f'sample{i}': ('control' if i < 4 else 'tumor') for i in range(1, 7)})
    with patch('viscose.Figure.save') as mock_savefig:
        characterize_monosaccharide('a1-3', mode = 'bond', modifications = True, rank = "Class", focus = "Actinopterygii",
                                    filepath = tmp_path / "mono.png")
        get_pca(df, [1, 1, 1, 2, 2, 2], filepath = tmp_path / "pca.png")
        get_roc(gdf, filepath = tmp_path / "roc.png")  # groups read off the contrasts
        multi = df.copy()
        for i in range(7, 10):
            multi[f'sample{i}'] = np.random.RandomState(i).randint(50, 500, 4)
        get_roc(multi, [1, 2, 3] * 3, [], filepath = tmp_path / "roc_multi.png")
        assert mock_savefig.call_count >= 4
    assert get_biodiversity(gdf)[0].shape[0] > 0
    res = pd.DataFrame({'Glycan': ['Gal(b1-4)Glc', 'Gal(b1-4)GlcNAc', 'Man(a1-3)Man'], 'Mean abundance': [.3, .35, .4],
                        'Log2FC': [1.5, -.5, .8], 'Effect size': [.6, -.3, .4], 'p-val': [.01, .04, .002], 'corr p-val': [.03, .06, .006]})
    get_volcano(res, filepath = str(tmp_path / "volcano.png"), annotate_volcano = True)
    assert (tmp_path / "volcano.png").exists()


def test_biosynthesis_contrast_and_extension_branches(tmp_path):
    raw = pd.DataFrame({'glycan': ["Gal(b1-4)Glc-ol", "Gal(b1-4)GlcNAc(b1-3)Gal(b1-4)Glc-ol", "Fuc(a1-2)Gal(b1-4)GlcNAc(b1-3)Gal(b1-4)Glc-ol"],
                        'sample1': [10.0, 5.0, 7.0], 'sample2': [8.0, 6.0, 8.0], 'sample3': [9.0, 4.0, 6.0], 'sample4': [11.0, 7.0, 9.0]})
    contrasts = {'sample1': 'ctrl', 'sample2': 'ctrl', 'sample3': 'tumor', 'sample4': 'tumor'}
    reaction = get_differential_biosynthesis(GlycoDataFrame(raw, contrasts = contrasts), analysis = "reaction")
    assert not reaction.empty
    # An all-NaN column here still leaves the frame non-empty, so emptiness alone does not tell us the statistics ran
    assert reaction.select_dtypes('number').notna().all().all()
    assert np.isfinite(reaction.select_dtypes('number').to_numpy(dtype = float)).all()
    path = tmp_path / "ab.csv"
    raw.to_csv(path, index = False)
    assert not get_differential_biosynthesis(str(path), group1 = ['sample1', 'sample2'], group2 = ['sample3', 'sample4'],
                                             analysis = "reaction").empty
    assert not get_biosynthetic_coherence(GlycoDataFrame(raw.set_index('glycan'), contrasts = contrasts))[0].empty
    net = construct_network(['Gal(b1-4)Glc-ol', 'Fuc(a1-2)Gal(b1-4)Glc-ol'])
    conservation_df = pd.DataFrame({'Species': ['Species1', 'Species2'], 'glycan': ['Gal(b1-4)Glc-ol'] * 2})
    network_dic = {'Species1': nx.Graph([('Gal(b1-4)Glc-ol', 'Fuc(a1-2)Gal(b1-4)Glc-ol')]),
                   'Species2': nx.Graph([('Gal(b1-4)Glc-ol', 'GlcNAc(b1-3)Gal(b1-4)Glc-ol')])}
    highlighted = highlight_network(net, highlight = 'conservation', conservation_df = conservation_df,
                                    network_dic = network_dic)
    assert nx.get_node_attributes(highlighted, 'abundance')['Gal(b1-4)Glc-ol'] == 200
    # Species without a network in network_dic are skipped instead of raising a KeyError
    conservation_df = pd.concat(
        [conservation_df, pd.DataFrame({'Species': ['Species3'], 'glycan': ['Gal(b1-4)Glc-ol']})])
    highlighted = highlight_network(net, highlight = 'conservation', conservation_df = conservation_df,
                                    network_dic = network_dic)
    assert nx.get_node_attributes(highlighted, 'abundance')['Gal(b1-4)Glc-ol'] == 200
    # Target composition is further away than the step budget allows
    assert extend_network(net, steps = 1, to_extend = {'Hex': 8, 'HexNAc': 4, 'dHex': 2}, auto_steps = True)[-1] == -1
    # Target composition already in the network: auto_steps still returns three values, with 0 steps
    assert extend_network(net, steps = 1, to_extend = {'Hex': 2}, auto_steps = True) == (net, {'Gal(b1-4)Glc-ol'}, 0)


_MILK_BIO = ["Gal(b1-4)Glc-ol", "Neu5Ac(a2-3)Gal(b1-4)Glc-ol", "Neu5Ac(a2-6)Gal(b1-4)Glc-ol",
             "Fuc(a1-2)Gal(b1-4)Glc-ol", "Gal(b1-4)GlcNAc(b1-3)Gal(b1-4)Glc-ol"]


def test_get_differential_biosynthesis_branchpoint_and_shadow():
    df = pd.DataFrame({'glycan': _MILK_BIO, 'sample1': [10., 5., 7., 3., 4.], 'sample2': [8., 6., 8., 2., 5.],
                       'sample3': [9., 4., 6., 6., 2.], 'sample4': [11., 7., 9., 7., 3.]})
    g1, g2 = ['sample1', 'sample2'], ['sample3', 'sample4']
    bp = get_differential_biosynthesis(df, group1 = g1, group2 = g2, analysis = "branchpoint")
    assert len(bp) > 0 and all(' -> ' in i for i in bp.index)
    rx = get_differential_biosynthesis(df, group1 = g1, group2 = g2, analysis = "reaction")
    assert "Neu5Ac(a2-3/6)" in rx.index  # shadow reaction merging both linkage variants
    assert 0 < rx.attrs['alpha'] < 1 and rx.attrs[
        'test'] == 'moderated t-test'  # so get_volcano thresholds at the same alpha
    assert set(rx['significant']) <= {True, False}


def test_get_biosynthetic_coherence_nothing_scorable():
    glycans = ["Gal(b1-4)Glc-ol", "Neu5Ac(a2-3)[Neu5Ac(a2-6)]Gal(b1-4)Glc-ol",  # both intermediates stay virtual
               "Fuc(a1-2)Gal(b1-4)Glc-ol"]
    df = pd.DataFrame(np.tile(np.array([[60., 20., 20.]]).T, (1, 6)), index = glycans,
                      columns = [f"g1_{i}" for i in range(3)] + [f"g2_{i}" for i in range(3)])
    with pytest.raises(ValueError):
        get_biosynthetic_coherence(df, list(df.columns[:3]), list(df.columns[3:]), n_permutations = 0)


@patch('glycowork.motif.draw.is_jupyter', return_value = True)
def test_plot_network_hierarchical_and_origin(mock_jupyter, sample_network):
    assert plot_network(sample_network, plot_format = 'hierarchical', draw_glycans = False) is not None  # diamond revisits a levelled node
    assert '<circle' not in plot_network(nx.DiGraph(), draw_glycans = False).data
    # A color set by hand on a node is kept, as are the palette's own names
    nx.set_node_attributes(sample_network, {n: 'red' for n in sample_network.nodes()}, 'origin')
    assert 'fill="#FF0000"' in plot_network(sample_network, plot_format = 'hierarchical', draw_glycans = False).data
    nx.set_node_attributes(sample_network, {n: 'a1' for n in sample_network.nodes()}, 'origin')
    assert 'fill="#A3214E"' in plot_network(sample_network, plot_format = 'hierarchical', draw_glycans = False).data


def test_choose_path_missing_alternative():
    g1 = nx.DiGraph([("A", "B"), ("A", "C"), ("B", "D"), ("C", "D")])
    nx.set_node_attributes(g1, {n: 0 for n in g1.nodes()}, 'virtual')
    g2 = nx.DiGraph([("A", "B"), ("B", "D")])  # lacks the C alternative
    nx.set_node_attributes(g2, {n: 0 for n in g2.nodes()}, 'virtual')
    out = choose_path({1: "A", 2: "B", 3: "D", 4: "C"}, ["s1", "s2"], {"s1": g1, "s2": g2})
    assert set(out) == {"B", "C"} and out["B"] > out["C"]


def test_lazy_loader_missing_metadata():
    loader = LazyLoader("glycowork", "motif")  # directory without contrasts.csv/datasets_metadata.csv
    loader._load_contrasts()
    assert loader._contrasts_map == {} and loader._paired_map == {} and loader._provenance_map == {} and loader._metadata_map == {}
    # a sample listed under two groups raises, since the loader keeps one group per sample and the last row would silently win
    tmp_dir = Path("test_tmp_contrasts")
    tmp_dir.mkdir(exist_ok = True)
    (tmp_dir / "contrasts.csv").write_text("dataset,group,samples,paired\nglycomics_x,KO1,\"s1,s2\",False\nglycomics_x,KO2,\"s2,s3\",False\n", encoding = 'utf-8')
    try:
        with patch('glycowork.glycan_data.loader.resources.files', return_value = tmp_dir), pytest.raises(ValueError, match = "'s2' is in both 'KO1' and 'KO2'"):
            LazyLoader("glycowork", "glycan_data")._load_contrasts()
    finally:
        shutil.rmtree(tmp_dir, ignore_errors = True)


def test_sample_metadata_table():
    glycomics_data_loader._load_contrasts()
    contrasts, meta = glycomics_data_loader._contrasts_map, glycomics_data_loader._metadata_map
    for d, variables in meta.items():
        for v, values in variables.items():
            assert values.index.is_unique and set(values.index) <= set(contrasts[d]), (d, v)
    for d in [d for d, p in glycomics_data_loader._paired_map.items() if p]:
        groups, subject = list(dict.fromkeys(contrasts[d].values())), meta[d]['subject']
        for a, b in zip(groups[0::2], groups[1::2]):  # subjects pair samples exactly as the paired tests always have, by position within the two groups
            assert [subject[s] for s in contrasts[d] if contrasts[d][s] == a] == [subject[s] for s in contrasts[d] if contrasts[d][s] == b], d


def test_permanova_with_permutation_sampled():
    coords = np.random.default_rng(42).normal(size = (10, 3))
    dist = pd.DataFrame(np.abs(coords[:, None, :] - coords[None, :, :]).sum(-1))
    f, p = permanova_with_permutation(dist, ['a'] * 5 + ['b'] * 5, permutations = 50)  # n>8 draws labels randomly
    assert np.isfinite(f) and 0 < p <= 1


def test_estimate_technical_variance_custom_scale():
    df = pd.DataFrame({'a1': [10., 20., 30.], 'a2': [12., 18., 33.], 'b1': [5., 25., 40.], 'b2': [6., 22., 38.]})
    out = estimate_technical_variance(df, ['a1', 'a2'], ['b1', 'b2'], num_instances = 4, custom_scale = 2.0)
    assert out.shape == (3, 16) and np.isfinite(out.values).all()


def test_parse_floating_bit_conflicting_fragments():
    with pytest.raises(ValueError):
        parse_floating_bit("Gal(b1-^)Glc|Man(b1-^)Glc")


@pytest.mark.parametrize("wurcs,expected", [
    ("WURCS=2.0/1,1,0/[a2122h-1b_1-5_2*NCC/3=O]/1/", "GlcNAcb"),  # single residue, no linkage block
    ("WURCS=2.0/1,1,0/[a2122h-1b_1-5_2*ZZZ]/1/", "Hexb"),  # unmappable modification falls back to the skeleton
    ("WURCS=2.0/1,1,0/[a2222h-1b_1-5]/1/", "D-Allb"),  # glycowork's unprefixed All is L-allose
    ("WURCS=2.0/1,1,0/[h2122h_3*OSO/3=O/3=O]/1/", "Glc3S-ol"),  # an alditol has no anomeric part to swap
    ("WURCS=2.0/1,1,0/[Aad22111m-2a_2-6_5*NCC/3=O_7*N]/1/", "Pse5Aca"),  # acyls on the amines of Pse are written as on Neu5Ac
    ("WURCS=2.0/1,1,0/[a2122A-1x_1-5_2*N]/1/", "GlcNA"),  # the 2-amine; GlcAN is the uronamide
    ("WURCS=2.0/1,1,0/[Aad21122m-2a_2-6_5*NCC/3=O_7*NCC/3=O]/1/", "Leg5Ac7Aca"),  # skeletons without a table entry are read off smiles.py's templates
    ("WURCS=2.0/1,1,0/[Aad112A-2x_2-6]/1/", "Dha"),
    ("WURCS=2.0/1,1,0/[Aadxxxxxh-2a_2-6_5*NCC/3=O]/1/", "Neu5Aca"),  # a sialic acid of unstated stereochemistry
    ("WURCS=2.0/1,1,0/[AUdxxxxxh_5*NCC/3=O]/1/", "Neu5Ac"),
    ("WURCS=2.0/1,1,0/[Aadxxxxxh-2a_2-6_5*NCCO/3=O]/1/", "Neu5Gca"),
    ("WURCS=2.0/1,1,0/[AUdxxxxxh_5*NCCO/3=O]/1/", "Neu5Gc"),
])
def test_wurcs_to_iupac_edge_cases(wurcs, expected):
    assert wurcs_to_iupac(wurcs) == expected


def test_resolve_motif_name_ambiguous():
    with pytest.raises(ValueError):
        resolve_motif_name("i antigen")  # normalizes onto both I_antigen and i_antigen


def test_add_sugar_ambiguous_monosaccharide():
    d = draw.Drawing(100, 100)
    add_sugar('Glc/Bogus', d)  # fewer than two known alternatives: nothing drawn
    assert len(d.elements) == 0
    add_sugar('Ara/Lyx', d)  # shape without a bicolour recipe falls back to a single symbol
    assert len(d.elements) > 0


def test_GlycoDraw_rescue_and_bad_method():
    assert GlycoDraw("Neu5Acα2-3Galβ1-4Glc", suppress = True) is not None  # greek letters route via rescue_glycans
    with pytest.raises(ValueError):
        GlycoDraw("Gal(b1-4)Glc", draw_method = 'bogus')
    assert GlycoDraw("Gal(b1-4)GlcNAc(b1-3)", repeat = True, highlight_linkages = [0], suppress = True) is not None


def test_GlycanDrawing_as_sticker(monkeypatch):
    from io import BytesIO
    from PIL import Image
    # the same SVG as drawing with sticker = True, but for glycorender's per-document filter IDs
    ids = lambda svg: re.sub(r'grad\d+_', '', svg)
    for glycan, kwargs in [("Neu5Ac(a2-3)Gal(b1-4)[Fuc(a1-3)]GlcNAc", {}), ("Gal(b1-3)GalNAc", {'shadow': True}),
                           ("Man(a1-3)[Man(a1-6)]Man(b1-4)GlcNAc(b1-4)GlcNAc", {'vertical': True}),
                           ("Man(a1-3)[Man(a1-6)]Man(b1-4)GlcNAc(b1-4)GlcNAc", {'compact': True}), ("Gal(b1-3)GalNAc", {'dim': 80})]:
        plain = GlycoDraw(glycan, suppress = True, **kwargs)
        native = GlycoDraw(glycan, suppress = True, sticker = True, **{k: v for k, v in kwargs.items() if k != 'shadow'})
        assert ids(plain.as_sticker().as_standalone_svg()) == ids(native.as_standalone_svg())
        assert native.as_sticker() is native
        assert not plain.sticker and plain.drawing_obj.width < native.drawing_obj.width
    # a sticker's PNG is transparent around its cut, a plain drawing's white
    corner = lambda d: Image.open(BytesIO(d._repr_png_()[0])).convert('RGBA').getpixel((0, 0))
    assert corner(GlycoDraw("Gal(b1-3)GalNAc", suppress = True, sticker = True))[3] == 0
    assert corner(GlycoDraw("Gal(b1-3)GalNAc", suppress = True)) == (255, 255, 255, 255)
    # a frontend with a dark background gets stickers from plain drawings, in its display and in Markdown
    monkeypatch.setenv('GLYCOWORK_DARK_DISPLAY', '1')
    plain = GlycoDraw("Gal(b1-3)GalNAc", suppress = True)
    assert corner(plain)[3] == 0
    assert 'feDropShadow' in base64.b64decode(plain.as_markdown().split('base64,')[1].split('"')[0]).decode('utf-8')


def test_GlycanDrawing_save_and_png(tmp_path):
    d = GlycoDraw("Gal(b1-4)Glc", suppress = True, shadow = True)
    d.save_svg(str(tmp_path / "x.svg"))
    assert (tmp_path / "x.svg").exists()
    png, md = d._repr_png_()
    assert isinstance(png, bytes) and md['width'] > 0
    s = GlycoDraw("Gal(b1-4)Glc", suppress = True, sticker = {'edge': 1.2})
    s.save_svg(str(tmp_path / "cut.svg"))
    assert 'feDropShadow' in (tmp_path / "cut.svg").read_text(encoding = "utf-8")  # cut layer drawn by glycorender
    assert isinstance(s._repr_png_()[0], bytes)
    # the returned object flattens vertical labels exactly like saving through filepath, upside-down diagonal linkage labels included
    GlycoDraw("Gal(b1-3)[Neu5Ac(a2-6)]GalNAc", vertical = True, filepath = str(tmp_path / "v_file.svg"))
    GlycoDraw("Gal(b1-3)[Neu5Ac(a2-6)]GalNAc", vertical = True, suppress = True).save_svg(str(tmp_path / "v_obj.svg"))
    assert re.findall(r'rotate\(([-\d.]+)\)" x', (tmp_path / "v_file.svg").read_text(encoding = "utf-8")) == re.findall(
        r'rotate\(([-\d.]+)\)" x', (tmp_path / "v_obj.svg").read_text(encoding = "utf-8"))
    # ALT text is escaped for the aria-label and describes the glycan as passed, not its internal rewrite
    GlycoDraw("Gal(b1-4)Glc", alt_text = 'Sialyl "LacNAc" & more', filepath = str(tmp_path / "alt.svg"))
    assert 'aria-label="Sialyl &quot;LacNAc&quot; &amp; more"' in (tmp_path / "alt.svg").read_text(encoding = "utf-8")
    # labels keep glycorender's 0.05 em tracking, as in the PNG and the PDF, all but a furanose ring's f
    flat = GlycoDraw("Gal4Pyr6Pyr(b1-3)Galf", suppress = True).as_standalone_svg()
    assert re.search(r'letter-spacing="0.05em"[^>]*>4Pyr6Pyr<', flat) and re.search(r'letter-spacing="0.05em"[^>]*>β3<', flat)
    assert not re.search(r'letter-spacing[^>]*><tspan font-style="italic">f', flat) and not re.search(r'letter-spacing[^>]*></text>', flat)
    GlycoDraw("GlcA(b1-3)GlcNAc(b1-4)", repeat = True, filepath = str(tmp_path / "rep.svg"))
    assert 'aria-label="SNFG diagram of GlcA(b1-3)GlcNAc(b1-4) drawn in horizontal standard style with linkage labels. Contains repeat unit."' in (
                tmp_path / "rep.svg").read_text(encoding = "utf-8")


def test_spread_glycans_single_and_overlapping():
    # A glycan with room stays at its natural spot, without a leader, and one past the page's edge comes back
    assert _spread_glycans([(20., 20., 10., 10., 20., 20.)], (100., 100.)) == ([[20., 20.]], [None], 0)
    assert _spread_glycans([(95., 20., 10., 10., 95., 20.)], (100., 100.))[0][0][0] <= 88
    clear = lambda a, b, gap: a[0] + a[2] + gap <= b[0] or b[0] + b[2] + gap <= a[0] or a[1] + a[3] + gap <= b[1] or b[1] + b[3] + gap <= a[1]
    # Many glycans on one point: all stay clear of each other and on the page, and each is joined to it by a leader that crosses nothing
    placements = [(100., 100., 40., 20., 100., 100.) for _ in range(6)]
    spots, leaders, tangles = _spread_glycans(placements, (300., 300.))
    boxes = [(x, y, 40., 20.) for x, y in spots]
    assert all(clear(boxes[i], boxes[j], 4.) for i in range(6) for j in range(i))
    assert all(0 <= x and x + 40 <= 300 and 0 <= y and y + 20 <= 300 for x, y, _w, _h in boxes)
    assert sum(leader is not None for leader in leaders) >= 3 and all(leader[:2] == (100., 100.) for leader in leaders if leader)
    assert tangles == 0
    # Nothing touches a blocked box
    wall = (90., 0., 200., 100.)
    x, y = _spread_glycans([(100., 50., 40., 20., 100., 50.)], (300., 300.), blocked = [wall])[0][0]
    assert x + 40 <= wall[0] or x >= wall[2] or y + 20 <= wall[1] or y >= wall[3]
    # A glycan avoids a point it would hide if another spot is as near, and its leader ends on a symbol it was given
    assert _spread_glycans([(100., 100., 40., 20., 100., 100.)], (300., 300.), marks = [(120., 110., 500.)])[0][0] != [100., 100.]
    far = _spread_glycans([(100., 100., 40., 20., 300., 110.)], (500., 300.), ports = [[(5., 10., 5.)]])[1][0]
    assert far is None or far[2:] != (140., 110.)
    # With no room anywhere the page grows: the glycan goes to the right of everything, clear of all
    spots = _spread_glycans([(0., 0., 80., 40., 10., 10.), (0., 0., 80., 40., 20., 20.)], (90., 50.))[0]
    assert clear((*spots[0], 80., 40.), (*spots[1], 80., 40.), 4.)
    assert _spread_glycans([], (100., 100.)) == ([], [], 0)


def test_figure_ink():
    svg = ('<svg width="400" height="300" viewBox="0 0 400 300">\n<metadata>viscose</metadata>\n'
           '<defs><clipPath id="c0"><rect x="50" y="40" width="340" height="220" transform="matrix(1 0 0 1 0 0)" /></clipPath></defs>\n'
           '<rect width="400" height="300" fill="#FFFFFF" />\n<g transform="matrix(1 0 0 -1 0 300)">\n'
           '<path d="M0 0L60 0L60 10L0 10Z" transform="matrix(1 0 0 1 100 280)" fill="#000000" />\n'
           '<g clip-path="url(#c0)"><path d="M198 148L202 148L202 152L198 152ZM218 148L222 148L222 152L218 152Z" fill="#FF0000" /></g>\n'
           '<g clip-path="url(#c0)"><path d="M100 150L112 150" fill="none" stroke="#000000" stroke-width="1" /></g>\n'
           '<g clip-path="url(#c0)"><path d="M100 60L112 60" fill="none" stroke="#000000" stroke-width="1" stroke-dasharray="1,3" /></g>\n'
           '<path d="M300 150C300 160 310 160 310 150Z" fill="#00FF00" stroke="#000000" stroke-width="1" />\n</g>\n'
           '<!-- a label -->\n<g transform="translate(20 30) matrix(1 0 0 1 0 0)" data-right="90.00"><path d="M0 0L1 1" fill="none" /></g>\n</svg>')
    blocked, marks = _figure_ink(svg, (400., 300.))
    # the plot area's outside, a title, a network's node, and a label left as text
    assert blocked[:3] == [(-1e4, -1e4, 50., 1e5), (-1e4, -1e4, 1e5, 40.), (-1e4, 260., 1e5, 1e5)]
    assert (100., 10., 160., 20.) in blocked and (20., 20., 90., 34.) in blocked
    assert any(left == 300. and right == 310. for left, _top, right, _bottom in blocked)
    # a point weighs more than a line, and a line more than a dotted guide
    weight = {(round(x), round(y)): w for x, y, w in marks}
    assert weight[(200, 150)] == 12. and weight[(220, 150)] == 12. and weight[(100, 150)] == 3. and weight[(100, 240)] == 0.5
    assert _figure_ink(svg.replace('<metadata>viscose</metadata>', ''), (400., 300.)) == ([], [])


def test_annotate_figure_keeps_glycans_clear():
    # Hits packed on one spot under a title: every drawing stays off the others and off the title, and all leaders end on symbols
    glycans = ['Neu5Ac(a2-3)Gal(b1-3)GalNAc', 'Gal(b1-3)[Neu5Ac(a2-6)]GalNAc', 'Fuc(a1-2)Gal(b1-3)GalNAc', 'GlcNAc(b1-6)[Gal(b1-3)]GalNAc',
              'Gal(b1-4)GlcNAc(b1-6)[Gal(b1-3)]GalNAc', 'Neu5Ac(a2-3)Gal(b1-4)GlcNAc(b1-6)[Gal(b1-3)]GalNAc']
    res = pd.DataFrame({'Glycan': glycans, 'Log2FC': [1.5] * 6, 'corr p-val': [0.04, 0.03, 0.02, 0.01, 0.005, 0.001], 'p-val': [0.01] * 6})
    for palette in ('aura', 'aura-dark'):
        fig, ax = subplots()
        ax.scatter([1.5] * 6, [1, 1.05, 1.1, 1.15, 1.2, 1.25])
        ax.scatter([-1, 3], [0, 2])
        ax.set(xlabel = 'Log2FC', title = 'A title')
        for i, g in enumerate(glycans):
            ax.annotate(g, (1.5, 1 + 0.05 * i), svg_label = True)
        svg = fig.in_palette(palette).to_svg()
        blocked, _marks = _figure_ink(svg, (float(re.search(r'width="([\d.]+)"', svg).group(1)), float(re.search(r'height="([\d.]+)"', svg).group(1))))
        result = annotate_figure(svg, scale_by_DE_res = res, x_thresh = 1)
        boxes = [(float(x), float(y), float(s) * float(w), float(s) * float(h)) for x, y, s, w, h in re.findall(
            r'<g transform="translate\(([-\d.]+) ([-\d.]+)\) scale\(([\d.]+) [\d.]+\)">\s*<svg[^>]*?width="([\d.]+)"[^>]*?height="([\d.]+)"', result)]
        assert len(boxes) == 6 and '<!-- Fuc' not in result
        # the canvases' margins may meet, their ink may not
        inner = [(x + m, y + m, w - 2 * m, h - 2 * m) for x, y, w, h in boxes for m in [0.1 * min(w, h)]]
        assert all(inner[i][0] + inner[i][2] <= inner[j][0] or inner[j][0] + inner[j][2] <= inner[i][0] or inner[i][1] + inner[i][3] <= inner[j][1]
                   or inner[j][1] + inner[j][3] <= inner[i][1] for i in range(6) for j in range(i))
        top = blocked[1][3]
        assert all(y >= top for _x, y, _w, _h in inner)


def test_get_time_series_motifs_transforms(sample_time_series_data):
    assert not get_time_series(sample_time_series_data, impute = False, motifs = True, transform = "ALR").empty
    with pytest.raises(ValueError):
        get_time_series(sample_time_series_data, impute = False, motifs = True, transform = "wrong")


def test_get_time_series_covariates(sample_time_series_data):
    df = sample_time_series_data
    cols = df.columns[1:].tolist()
    rng = np.random.default_rng(0)
    cov = pd.DataFrame({'sex': rng.choice(['F', 'M'], len(cols)), 'batch': rng.normal(size = len(cols))}, index = cols)
    res = get_time_series(df, impute = False, transform = "Nothing", covariates = cov).set_index('Glycan')
    assert res.attrs['test'] == 'moderated trend given covariates'
    # The trend given the covariates is the time coefficient of one least-squares fit of each feature on time and the covariates, tested against moderated residual variances
    pre = impute_and_normalize(replace_outliers_winsorization(df.copy(), relative = True), [cols], impute = False).set_index('glycan')
    time = np.array([float(c.split('_')[1][1:]) for c in cols])
    design = np.column_stack([np.ones(len(cols)), time, (cov['sex'] == 'M').astype(float), cov['batch']])
    beta, ssr = np.linalg.lstsq(design, pre[cols].to_numpy(dtype = float).T, rcond = None)[:2]
    dfr = len(cols) - design.shape[1]
    assert res.loc[pre.index, 'Change'].to_numpy() == pytest.approx(beta[1])
    assert res.loc[pre.index, 'p-val'].to_numpy() == pytest.approx(_moderated_test(ssr / dfr, dfr, est = beta[1], var = np.linalg.inv(design.T @ design)[1, 1])[0])
    # Without covariates nothing changes, and a bare number is read as the timepoint, not with its first digit dropped
    plain = get_time_series(df, impute = False, transform = "Nothing")
    bare = df.rename(columns = {c: c.replace('_h', '_') for c in cols})
    assert get_time_series(bare, impute = False, transform = "Nothing").equals(plain)
    with pytest.raises(ValueError, match = "linear trend"):
        get_time_series(df, impute = False, degree = 2, covariates = cov)
    with pytest.raises(ValueError, match = "explain the timepoints"):
        get_time_series(df, impute = False, covariates = pd.Series(2 * time + 1, index = cols))
    with pytest.raises(ValueError, match = "repeats another covariate"):
        get_time_series(df, impute = False, covariates = cov.assign(dose = 2 * cov['batch']))


def test_get_differential_expression_covariates_sparse_motif_parts():
    # H type 2 without its Lewis Y fucose in one sample of each group: the redistribution between it and Lewis Y is left untested, the rest is not stopped
    rng = np.random.default_rng(0)
    glycans = ['Gal(b1-3)GalNAc', 'Neu5Ac(a2-3)Gal(b1-3)GalNAc', 'GlcNAc(b1-3)GalNAc', 'Gal(b1-4)GlcNAc(b1-3)GalNAc',
               'Fuc(a1-2)Gal(b1-4)[Fuc(a1-3)]GlcNAc(b1-3)GalNAc', 'Fuc(a1-2)Gal(b1-4)GlcNAc(b1-3)GalNAc']
    X = rng.uniform(5, 30, (len(glycans), 14))
    X[5, :] = 0
    X[5, [0, 6]] = 3
    cols = [f's{i}' for i in range(14)]
    df = pd.DataFrame(X, columns = cols)
    df.insert(0, 'glycan', glycans)
    res = get_differential_expression(df, group1 = cols[:6], group2 = cols[6:], motifs = True, impute = False,
                                      covariates = pd.DataFrame({'depth': rng.normal(size = 14)}, index = cols))
    assert 'H_antigen_type2' in set(res['Glycan'])


def test_get_jtk_motifs_transforms(sample_jtk_df):
    for transform in ("ALR", "Nothing"):
        assert not get_jtk(sample_jtk_df, timepoints = 8, interval = 3, periods = [12, 24], motifs = True,
                           transform = transform).empty
    with pytest.raises(ValueError):
        get_jtk(sample_jtk_df, timepoints = 8, interval = 3, periods = [12], motifs = True, transform = "wrong")


def test_clean_protein_sequences_filters_and_raises():
    with pytest.warns(UserWarning, match = "Skipped 3 invalid"):
        assert _clean_protein_sequences(["ACDEF", None, "  ", "ACD1EF", "acdef", "ACDEF"], max_len = 3) == ["ACD"]
    with pytest.raises(ValueError):
        _clean_protein_sequences([])


def test_glycoworkbench_to_iupac_unparseable():
    assert glycoworkbench_to_iupac("nonsense") == "nonsense"


def test_parse_formula():
    assert _parse_formula('~ a * b + x') == ([('a',), ('b',), ('x',), ('a', 'b')], [], None)
    assert _parse_formula('~ (a + b + c)^2')[0] == [('a',), ('b',), ('c',), ('a', 'b'), ('a', 'c'), ('b', 'c')]
    assert _parse_formula('~ (a + b + x)^3 - a:b:x')[0] == [('a',), ('b',), ('x',), ('a', 'b'), ('a', 'x'), ('b', 'x')]
    assert _parse_formula('~ a * b - a:b')[0] == [('a',), ('b',)]
    assert _parse_formula('~ C(t) + a:b') == ([('t',), ('a', 'b')], ['t'], None)
    assert _parse_formula('~ 0 + g')[0] == _parse_formula('g - 1')[0] == [('g',)]  # no intercept to drop, as contrasts are taken over cells
    assert _parse_formula('~ b:a + a')[0] == [('a',), ('b', 'a')]  # by degree, variables in order of appearance, as R orders them
    assert _parse_formula('~ `ST3GAL1+2` + a')[0] == [('ST3GAL1+2',), ('a',)]
    assert _parse_formula('~ (1 | s) + a * b') == _parse_formula('~ a * b + (1|`s`)') == ([('a',), ('b',), ('a', 'b')], [], 's')
    for bad, msg in [('y ~ a', 'left-hand side'), ('~ 1', 'no terms'), ('~ a +', 'unexpected end'), ('~ (a + b', 'expected'), ('~ a:1', 'stand alone'),
                     ('~ C(a + b)', 'expected'), ('~ a^x', 'positive whole number'), ('~ 3b', 'backticks'), ('~ (1 | s)', 'beside its random effect'), ('~ s + a + (1 | s)', 'both as a term'),
                     ('~ a + (a | s)', 'one intercept'), ('~ a + (1 | s/t)', 'one intercept'), ('~ a + (1 | s) + (1 | t)', 'one intercept'), ('~ a * (1 | s)', 'one intercept'), ('~ a - (1 | s)', 'one intercept')]:
        with pytest.raises(ValueError, match = msg):
            _parse_formula(bad)


def _repeated_measures(rng, features = 30, subjects = 12):
    # subjects of two groups, each sampled before and after; how much subjects differ varies between features
    meta = pd.DataFrame({'group': np.repeat(['ctrl', 'case'], subjects), 'time': pd.Categorical(['pre', 'post'] * subjects, ['pre', 'post']), 'subject': np.repeat([f'P{i}' for i in range(subjects)], 2)}, index = [f'x{i}' for i in range(2 * subjects)])
    meta['group'] = pd.Categorical(meta['group'], ['ctrl', 'case'])
    return meta, rng.normal(size = (features, 2 * subjects)) + (rng.normal(size = (features, subjects)) * rng.uniform(0.3, 2, (features, 1)))[:, np.repeat(np.arange(subjects), 2)] + 10


def test_random_intercept():
    from scipy.stats import ttest_ind
    from scipy.spatial.distance import pdist, squareform
    from glycowork.glycan_data.stats import _linear_fit, _moderated_test, manova_design, hotellings_t2, permanova_design, permanova_with_permutation
    # one feature alone shares nothing: the split-plot tests of R's aov(Error(s))
    meta = pd.DataFrame({'s': np.repeat([f'p{i}' for i in range(8)], 2), 'g': np.repeat(['a', 'b'], 8), 'e': ['pre', 'post'] * 8}, index = range(16))
    y = np.array([[3.1, 4.0, 2.2, 2.9, 3.7, 4.8, 2.5, 2.4, 5.1, 6.6, 4.2, 5.9, 4.4, 5.0, 3.9, 6.1]])
    d = _design_matrix(meta, '~ g * e + (1 | s)')
    for term, F in [('g', 15.546848381601347), ('e', 25.5622119815668), ('g:e', 3.995391705069145)]:
        r = _linear_fit(y, d, hypothesis = _hypothesis(d, term))
        assert r['ssh'][0] / (r['ssr'][0] / r['dfr'][0]) == pytest.approx(F, rel = 1e-9) and r['dfr'][0] == pytest.approx(6)
    assert r['sd'][0] == pytest.approx(np.sqrt((5.87 / 6 + 1.085 / 6) / 2))  # of one sample, between and within subjects together
    # unbalanced: with lme's variance ratio, lme's estimates
    sub = np.repeat(np.arange(9), [1, 2, 3, 4, 2, 3, 1, 3, 2])
    u = pd.DataFrame({'g': np.array(['a', 'b'])[sub % 2], 's': sub, 'x': np.arange(21) % 5}, index = range(21))
    ud, V = _design_matrix(u, '~ g + x + (1 | s)'), np.eye(21) + 0.8 * (sub[:, None] == sub)
    z = np.random.default_rng(1).normal(size = (4, 21))
    r = _linear_fit(z, dict(ud, pool = (0.8, np.inf)), hypothesis = _hypothesis(ud, 'g'))
    W = np.linalg.solve(ud['X'].T @ np.linalg.solve(V, ud['X']), ud['X'].T @ np.linalg.inv(V))
    assert np.allclose(r['est'][:, 0], z @ W[1]) and np.allclose(r['var'], W[1] @ W[1])
    # many features: with each stratum on its own, the tests of subject means, of changes, and of their differences between groups
    rng = np.random.default_rng(0)
    meta, Y = _repeated_measures(rng)
    d, M, D, case = _design_matrix(meta, '~ group * time + (1 | subject)'), (Y[:, ::2] + Y[:, 1::2]) / 2, Y[:, 1::2] - Y[:, ::2], np.arange(12) >= 6
    own = dict(d, pool = (1.0, np.inf))
    p = {t: (lambda f: _moderated_test(f['ssr'] / f['dfr'], f['dfr'], est = f['est'][:, 0], var = f['var'], moderate = False)[0])(_linear_fit(Y, own, hypothesis = _hypothesis(d, t))) for t in ('group', 'group:time')}
    assert np.allclose(p['group'], ttest_ind(M[:, case], M[:, ~case], axis = 1).pvalue) and np.allclose(p['group:time'], ttest_ind(D[:, case], D[:, ~case], axis = 1).pvalue)
    # sharing between features adds df, never more than the other stratum has
    f = _linear_fit(Y, d, hypothesis = _hypothesis(d, 'group'))
    assert f['pool'][0] > 0 and np.isfinite(f['pool'][1]) and (f['dfr'] > 10).all() and (f['dfr'] <= 20).all() and np.allclose(f['est'][:, 0], (M[:, case].mean(axis = 1) - M[:, ~case].mean(axis = 1)))
    # a subject left with one sample still counts between subjects, a feature with a group unmeasured does not
    Z = Y.copy()
    Z[0, 1], Z[1, 12:] = np.nan, np.nan
    g = _linear_fit(Z, d, hypothesis = _hypothesis(d, 'group'))
    assert np.isfinite(g['ssh'][0]) and np.isnan(g['ssh'][1]) and g['full'].tolist()[:3] == [True, False, True]
    # several log-ratios or a distance matrix at once
    for t, one, two, pair in [('group', M[:3, ~case], M[:3, case], False), ('group:time', D[:3, ~case], D[:3, case], False)]:
        assert manova_design(Y[:3], d['X'], _hypothesis(d, t), 6, blocks = d['blocks'])[1] == pytest.approx(hotellings_t2(one.T, two.T, paired = pair)[1], rel = 1e-4)
    d1, fixed = _design_matrix(meta, '~ time + (1 | subject)'), _design_matrix(meta, '~ subject + time')
    assert manova_design(Y[:3], d1['X'], _hypothesis(d1, 'time'), 12, blocks = d1['blocks'])[1] == pytest.approx(hotellings_t2(Y[:3, ::2].T, Y[:3, 1::2].T, paired = True)[1], rel = 1e-4)
    dist = squareform(pdist(Y.T))
    assert permanova_design(dist, d, _hypothesis(d, 'group'), permutations = 99, random_state = 0)[0] == pytest.approx(permanova_with_permutation(squareform(pdist(M.T)), case.tolist(), permutations = 9, random_state = 0)[0])
    assert permanova_design(dist, d1, _hypothesis(d1, 'time'), permutations = 99, random_state = 0) == pytest.approx(permanova_design(dist, fixed, _hypothesis(fixed, 'time'), permutations = 99, random_state = 0))
    assert permanova_design(dist, d, _hypothesis(d, 'post:case - post:ctrl'), permutations = 99, random_state = 0)[0] == pytest.approx(permanova_with_permutation(dist[1::2, 1::2], case.tolist(), permutations = 9, random_state = 0)[0])
    # a feature that does not change has a change of exactly 0, whatever its level, and a small change stays
    still, aged = np.repeat(rng.uniform(-12, 30, (50, 1)), 21, axis = 1), meta.assign(age = rng.normal(50, 10, len(meta))).iloc[:21]
    for formula, term in [('~ time + (1 | subject)', 'time'), ('~ group + age + (1 | subject)', 'group'), ('~ time + age', 'time'), ('~ group * time', 'group:time')]:
        des = _design_matrix(aged, formula)
        f, g = [_linear_fit(still + shift * des['X'][:, _hypothesis(des, term)[0]] @ np.abs(_hypothesis(des, term)[1]).T.sum(axis = 1), des, hypothesis = _hypothesis(des, term)) for shift in (0, 1e-6)]
        assert not f['est'].any() and not f['ssh'].any() and np.allclose(g['est'], 1e-6, rtol = 1e-3)
    # one subject per group leaves nothing to test the groups against
    few = meta[meta.subject.isin(['P0', 'P6'])]
    fd = _design_matrix(few, '~ group + (1 | subject)')
    with pytest.raises(ValueError, match = 'two or more of them per group'):
        _linear_fit(Y[:, [0, 1, 12, 13]], fd, hypothesis = _hypothesis(fd, 'group'))
    for bad, msg in [(meta.iloc[::2], 'a level of its own'), (meta[meta.subject == 'P0'].assign(group = ['a', 'b']), 'share one')]:
        with pytest.raises(ValueError, match = msg):
            _design_matrix(bad, '~ group + (1 | subject)')


def test_random_intercept_analyses():
    from glycowork.motif.analysis import _absent_tests, _formula_setup
    rng = np.random.default_rng(3)
    glycans = ['Neu5Ac(a2-3)Gal(b1-3)GalNAc', 'Gal(b1-3)GalNAc', 'Neu5Ac(a2-3)Gal(b1-3)[Neu5Ac(a2-6)]GalNAc', 'Gal(b1-3)[Neu5Ac(a2-6)]GalNAc', 'Gal(b1-3)[GlcNAc(b1-6)]GalNAc', 'Gal(b1-3)[Gal(b1-4)GlcNAc(b1-6)]GalNAc',
               'Neu5Ac(a2-3)Gal(b1-3)[Gal(b1-4)GlcNAc(b1-6)]GalNAc', 'Neu5Ac(a2-3)Gal(b1-3)[Neu5Ac(a2-3)Gal(b1-4)GlcNAc(b1-6)]GalNAc', 'Fuc(a1-2)Gal(b1-3)GalNAc', 'Fuc(a1-2)Gal(b1-3)[Gal(b1-4)GlcNAc(b1-6)]GalNAc', 'GlcNAc(b1-3)GalNAc', 'Neu5Ac(a2-6)GalNAc']
    meta, Y = _repeated_measures(rng, features = 12)
    Y[0, 12:] += 6
    Y[1, 1::2] += 5
    df = GlycoDataFrame(pd.DataFrame(2 ** Y, columns = meta.index).assign(glycan = glycans)[['glycan', *meta.index]])
    f = '~ group * time + (1 | subject)'
    # complete pairs are preprocessed as pairs, so the formula of paired = True is the paired call, also where the reference of ALR is searched within pairs
    *_, before, after, paired = _formula_setup(df, meta, '~ time + (1 | subject)', None, True)
    assert paired and meta.loc[before, 'subject'].tolist() == meta.loc[after, 'subject'].tolist() and not _formula_setup(df, meta, '~ group + (1 | subject)', None, True)[-1]
    colon = glycomics_data_loader.human_colorectal_N_PMID26085185
    pairs, model = [get_differential_expression(colon, **k).set_index('Glycan')['p-val'] for k in ({}, {'formula': '~ group + (1 | subject)'})]
    assert np.allclose(pairs, model[pairs.index])
    res = get_differential_expression(df, metadata = meta, formula = f, contrast = ('group', 'case', 'ctrl'))
    assert res.set_index('Glycan').significant[glycans[0]] and res.attrs['alpha'] == pytest.approx(get_alphaN(24)) and np.isfinite(res['Effect size']).all()
    # technical replicates: the subjects count, not the samples
    tech = get_differential_expression(df, metadata = meta, formula = '~ group + (1 | subject)')
    assert tech.attrs['alpha'] == pytest.approx(get_alphaN(12)) and tech.set_index('Glycan').significant[glycans[0]]
    assert (tech.set_index('Glycan')['p-val'] > get_differential_expression(df, metadata = meta, formula = '~ group').set_index('Glycan')['p-val'].reindex(tech['Glycan'])).mean() > 0.5
    motifs = get_differential_expression(df, metadata = meta, formula = f, contrast = ('time', 'post', 'pre'), motifs = True)
    assert {'Redistribution p-val', 'Residual p-val'} <= set(motifs.columns) and motifs['Redistribution p-val'].notna().any()
    anova, posthoc = get_glycanova(df, metadata = meta, formula = f, test = 'time', motifs = True)
    assert anova.significant.any() and len(posthoc)
    assert get_glycanova(df, metadata = meta, formula = f, test = 'group:time')[0]['p-val'].notna().all()
    trend = get_time_series(df, metadata = meta.assign(day = (meta.time == 'post') * 3.0 + np.arange(24) % 3), formula = '~ day + (1 | subject)')
    assert trend.set_index('Glycan').significant[glycans[1]] and trend.attrs['alpha'] == pytest.approx(get_alphaN(24))
    replicates = get_time_series(df, metadata = meta.assign(day = np.repeat(np.arange(12) % 4, 2) * 1.0), formula = '~ day + (1 | subject)')  # one day per subject, two samples each
    assert replicates.attrs['alpha'] == pytest.approx(get_alphaN(12)) and replicates['p-val'].between(0, 1).all()
    for test in ('group', 'time'):
        stats, _ = get_biodiversity(df, metadata = meta, formula = f, test = test, permutations = 99)
        assert 'Beta diversity (PERMANOVA)' in stats.Metric.values and stats['p-val'].between(0, 1).all()
    assert len(get_differential_biosynthesis(df, metadata = meta, formula = f, contrast = ('group', 'case', 'ctrl')))
    lectins = pd.DataFrame(Y[:8].T, columns = ['SNA', 'MAL-II', 'ConA', 'PNA', 'WGA', 'UEA-I', 'AAL', 'LCA'], index = meta.index).rename_axis('sample').reset_index()
    assert get_lectin_array(lectins, metadata = meta, formula = '~ group + (1 | subject)')['p-val'].between(0, 1).all()
    with pytest.raises(ValueError, match = "'~ subject"):
        get_cosinor(df, np.tile([0., 6, 12, 18], 6), metadata = meta, formula = '~ rhythm + (1 | subject)', periods = 24)
    # a glycan absent from a whole cell is tested on detection by subject: between groups Fisher's exact test of 6 against 6 subjects, within them McNemar's of 12 pairs, whatever the samples per subject
    for formula, spec, seen, p in [('~ group + (1 | subject)', None, meta.group == 'case', 2 / 924), ('~ time + (1 | subject)', None, meta.time == 'post', 2 / 2 ** 12), (f, ('group', 'case', 'ctrl'), meta.group == 'case', 2 / 924)]:
        design, _, layout, *_ = _formula_setup(df, meta, formula, spec, True)
        got = _absent_tests(Y[:1], seen.to_numpy()[None], np.zeros((1, 24)), design, layout)
        assert got[0][0] == pytest.approx(p) and got[2][0] == pytest.approx(np.pi)


def test_random_intercept_glycoshift():
    rng = np.random.default_rng(5)
    meta, _ = _repeated_measures(rng)
    comps = ['H5N2', 'H5N4', 'H5N4F1', 'H5N4F1A1', 'H5N4F1A2', 'H6N2', 'H6N5F1A3']
    rows = {f'P{s}_10_{c}': 2 ** (rng.normal(size = 24) * 0.3 + np.repeat(rng.normal(size = 12), 2) + 8 + (np.arange(24) >= 12) * (c in comps[4:5]) * 3 * (s == 0)) for s in range(4) for c in comps}
    df = pd.DataFrame(rows, index = meta.index).T.rename_axis('glycoform').reset_index()
    res = get_glycoshift_per_site(df, metadata = meta, formula = '~ group + (1 | subject)', contrast = ('group', 'case', 'ctrl'))
    ignored = get_glycoshift_per_site(df, metadata = meta, formula = '~ group', contrast = ('group', 'case', 'ctrl'))
    assert len(res) == 4 and np.allclose(res.filter(like = '_coefficient'), ignored.loc[res.index].filter(like = '_coefficient')) and res.attrs['alpha'] == pytest.approx(get_alphaN(12))
    rest = [i for i in res.index if not i.startswith('P0')]  # two samples per subject are no two subjects
    assert res.Condition_corr_pval.loc[rest].mean() > ignored.Condition_corr_pval.loc[rest].mean()
    sites = get_biodiversity(df, metadata = meta, formula = '~ group + (1 | subject)', metrics = ['alpha'])[0]
    assert len(sites) == 12 and sites['p-val'].between(0, 1).all()
    # a site with one glycoform on one side is called no more strongly than complete separation of the subjects allows, or of the pairs within them
    for side, contrast, least in ((meta['group'] == 'ctrl', ('group', 'case', 'ctrl'), 2 / 924), (meta['time'] == 'pre', ('time', 'post', 'pre'), 2 / 2 ** 12)):
        flat = df.set_index('glycoform')
        flat.loc[[f'P1_10_{c}' for c in comps[1:]], side.to_numpy()] = 0.0
        for formula in ('~ group + time + (1 | subject)', '~ group * time + (1 | subject)'):
            p = get_biodiversity(flat.reset_index(), metadata = meta, formula = formula, test = contrast, metrics = ['alpha'])[0].set_index('Metric')['p-val']
            assert np.allclose(p[[f'P1_10_{m}' for m in ('species_richness', 'shannon_diversity', 'simpson_diversity')]], least)


def test_design_matrix_and_hypothesis():
    meta = pd.DataFrame({'a': list('ppppqqqrrrrrpq'), 'b': pd.Categorical(['WT', 'KO', 'WT', 'KO', 'WT', 'KO', 'KO', 'WT', 'KO', 'WT', 'KO', 'KO', 'WT', 'WT'], categories = ['WT', 'KO']),
                         'x': [1.2, 0.4, 2.2, 1.9, 0.7, 1.1, 2.8, 0.3, 1.6, 2.4, 0.9, 1.3, 2.0, 1.5], 't': [0, 4, 8, 0, 4, 8, 0, 4, 8, 0, 4, 8, 0, 4]}, index = [f's{i}' for i in range(14)])
    y = np.array([3.1, 4.0, 3.6, 5.2, 2.2, 3.9, 4.8, 1.0, 2.9, 2.1, 3.3, 3.0, 3.9, 2.6])
    d = _design_matrix(meta, '~ a * b + x')
    assert d['columns'] == ['Intercept', 'a[q]', 'a[r]', 'b[KO]', 'x', 'a[q]:b[KO]', 'a[r]:b[KO]']  # categories keep their order, other levels are sorted
    assert np.allclose(d['X'][1], [1, 0, 0, 1, 0.4 - meta['x'].mean(), 0, 0])  # numeric variables are centered
    # type II sums of squares and equally weighted cell-mean contrasts as R gives them (lm of nested models; predict over every cell, x at its mean)
    for term, ss in [('a', 6.64112089051859), ('b', 7.54940588111388), ('x', 1.73149016285419), ('a:b', 0.0119569152113598)]:
        cols, L, _ = _hypothesis(d, term)
        X = d['X'][:, cols]
        est = L @ np.linalg.lstsq(X, y, rcond = None)[0]
        assert est @ np.linalg.solve(L @ np.linalg.inv(X.T @ X) @ L.T, est) == pytest.approx(ss, rel = 1e-10)
    assert _hypothesis(d, 'a')[0] == [0, 1, 2, 3, 4]  # a main effect beside its interaction is tested in the additive model
    beta = np.linalg.lstsq(d['X'], y, rcond = None)[0]
    for contrast, ref in [(('b', 'KO', 'WT'), 1.49004675389877), ('r - p', -1.66805751670903), (('a', 'r', 'p'), -1.66805751670903),
                          ('q:KO - q:WT - (p:KO - p:WT)', 0.0708509837145801), ('(q:KO - q:WT - p:KO + p:WT) * 2 / 2', 0.0708509837145801)]:
        assert (_hypothesis(d, contrast)[1] @ beta)[0] == pytest.approx(ref, rel = 1e-10)
    assert _hypothesis(d, [('b', 'KO', 'WT'), 'r - p'])[1].shape == (2, 7) and _hypothesis(d, 'a:b')[1].shape == (2, 7)
    for bad, msg in [('p', 'sum to 1'), ('p - p', 'zero'), ('zz - p', 'not a level'), ('p:p - q', 'each variable once'), ('2 * p', 'sum to 2'), ('p * q - r', 'nonzero numbers'),
                     (['a', 'r - p'], 'on its own'), (('a', 'r'), 'variable, level, reference'), (('a', 'zz', 'p'), 'not a level'), (('a', 'p', 'p'), 'is zero'), (np.ones((1, 3)), 'one column per design column'), (['r - p', 'p - r'], 'linearly independent')]:
        with pytest.raises(ValueError, match = msg):
            _hypothesis(d, bad)
    # R's coding: a factor is coded by indicators where the term without it is absent
    assert _design_matrix(meta, '~ a + a:b')['columns'] == ['Intercept', 'a[q]', 'a[r]', 'a[p]:b[KO]', 'a[q]:b[KO]', 'a[r]:b[KO]']
    slopes = _design_matrix(meta, '~ x:a + b')
    assert slopes['columns'] == ['Intercept', 'b[KO]', 'x:a[p]', 'x:a[q]', 'x:a[r]']
    with pytest.raises(ValueError, match = 'zero'):  # without a main effect, a's levels do not differ at the mean of x
        _hypothesis(slopes, ('a', 'r', 'p'))
    timed = _design_matrix(meta, '~ C(t) * b')
    assert timed['levels']['t'] == ['0', '4', '8'] and _hypothesis(timed, 't[8]:KO - t[0]:KO')[1].shape == (1, 6)
    assert _design_matrix(meta, '~ t')['centers'] == {'t': meta['t'].mean()}
    knockouts = _design_matrix(pd.DataFrame({'g1': ['WT', 'KO'] * 4, 'g2': ['WT'] * 4 + ['KO'] * 4}), '~ g1 * g2')
    with pytest.raises(ValueError, match = r'write it as g1\[KO\]'):  # a level two variables share needs its variable
        _hypothesis(knockouts, 'KO - WT')
    assert _hypothesis(knockouts, 'g1[KO]:g2[KO] - g1[WT]:g2[KO]')[1].tolist() == [[0, -1, 0, 0]]  # strings sort, so KO is the reference here
    rev = _design_matrix(meta, '~ a', samples = meta.index[::-1])
    assert np.array_equal(rev['X'], _design_matrix(meta, '~ a')['X'][::-1]) and _design_matrix(meta['a'], '~ a')['columns'] == ['Intercept', 'a[q]', 'a[r]']
    for formula, data, msg in [('~ a + zz', meta, "lacks"), ('~ a', meta.assign(a = meta['a'].where(meta['x'] > 0.5)), 'missing values'), ('~ a + b', meta.assign(b = 'WT'), 'for every sample'),
                               ('~ a * b', meta[~((meta['a'] == 'r') & (meta['b'] == 'WT'))], 'No sample has a = r, b = WT'), ('~ a:b', meta, 'confounded'), ('~ a', pd.concat([meta, meta]), 'more than once')]:
        with pytest.raises(ValueError, match = msg):
            _design_matrix(data, formula)
    with pytest.raises(ValueError, match = 'no row for samples'):
        _design_matrix(meta, '~ a', samples = ['s1', 'zz'])


def test_linear_fit():
    from glycowork.glycan_data.stats import _linear_fit, _covariate_fit
    meta = pd.DataFrame({'a': list('ppppqqqrrrrrpq'), 'b': pd.Categorical(['WT', 'KO', 'WT', 'KO', 'WT', 'KO', 'KO', 'WT', 'KO', 'WT', 'KO', 'KO', 'WT', 'WT'], categories = ['WT', 'KO']),
                         'x': [1.2, 0.4, 2.2, 1.9, 0.7, 1.1, 2.8, 0.3, 1.6, 2.4, 0.9, 1.3, 2.0, 1.5]}, index = [f's{i}' for i in range(14)])
    y = np.array([3.1, 4.0, 3.6, 5.2, 2.2, 3.9, 4.8, 1.0, 2.9, 2.1, 3.3, 3.0, 3.9, 2.6])
    Y = np.vstack([y, np.where(np.arange(14) < 2, np.nan, y)])  # the second feature was not measured in two samples
    d = _design_matrix(meta, '~ a * b + x')
    # residual SS and df, type II SS and an equally weighted comparison with its variance factor, as R's lm gives them (each feature over the samples it was measured in)
    for term, ss in [('a', 6.64112089051859), ('b', 7.54940588111388), ('x', 1.73149016285419), ('a:b', 0.0119569152113598)]:
        assert _linear_fit(Y, d, _hypothesis(d, term))['ssh'][0] == pytest.approx(ss, rel = 1e-10)
    r = _linear_fit(Y, d, _hypothesis(d, ('b', 'KO', 'WT')))
    assert np.allclose(r['ssr'], [0.491843170479149, 0.363591660110148], rtol = 1e-10) and r['dfr'].tolist() == [7, 5]
    assert np.allclose(r['est'][:, 0], [1.49004675389877, 1.55388145816942], rtol = 1e-10) and np.allclose(r['var'], [0.296552553683308, 0.378791852434654], rtol = 1e-10)
    # a design of cells alone, solved in closed form
    cells = _design_matrix(meta, '~ a * b')
    r = _linear_fit(Y, cells, _hypothesis(cells, ('b', 'KO', 'WT')))
    assert r['ssr'][0] == pytest.approx(2.22333333333333, rel = 1e-10) and r['dfr'][0] == 8 and r['est'][0, 0] == pytest.approx(1.51111111111111, rel = 1e-10) and r['var'][0] == pytest.approx(0.296296296296296, rel = 1e-10)
    assert _linear_fit(Y, cells, _hypothesis(cells, 'a:b'))['ssh'][0] == pytest.approx(0.427431372549019, rel = 1e-10)
    # one-way and ANCOVA agree with _covariate_fit
    rng = np.random.default_rng(0)
    Z = rng.normal(size = (30, 14))
    Z[rng.random(Z.shape) < 0.1] = np.nan
    for formula, cov in [('~ a', None), ('~ a + x', meta[['x']])]:
        des = _design_matrix(meta, formula)
        r, old = _linear_fit(Z, des, _hypothesis(des, 'a')), _covariate_fit(Z, meta['a'].to_numpy(), cov, list(meta.index))
        assert np.allclose(r['ssr'], old[1], equal_nan = True) and np.allclose(r['dfr'], old[2], equal_nan = True) and np.allclose(r['ssh'], old[3], equal_nan = True)
    # a level not measured drops out, as R's lm drops it, unless the hypothesis involves it
    W = np.where(meta['a'].to_numpy() == 'r', np.nan, y)[None]
    assert np.isfinite(_linear_fit(W, d, _hypothesis(d, ('a', 'q', 'p')))['est']).all() and np.isnan(_linear_fit(W, d, _hypothesis(d, ('b', 'KO', 'WT')))['est']).all()
    # a paired design: subject absorbs the factor that varies only between subjects, and the interaction is the difference of the mean differences within subjects
    pm = pd.DataFrame({'s': [f'S{i // 2}' for i in range(16)], 'e': pd.Categorical(['pre', 'post'] * 8, ['pre', 'post']), 'w': ['G1'] * 8 + ['G2'] * 8}, index = [f'x{i}' for i in range(16)])
    with pytest.warns(UserWarning, match = "'w' only varies between the levels of other terms"):
        paired = _design_matrix(pm, '~ w + s + e + e:w')
    assert paired['absorbed'] == [('w',)] and 'w[G2]' not in paired['columns']
    for bad, msg in [('w', 'absorbed'), (('w', 'G2', 'G1'), 'not estimable')]:
        with pytest.raises(ValueError, match = msg):
            _hypothesis(paired, bad)
    P = rng.normal(size = (5, 16))
    P[0, 3] = np.nan  # one pair left incomplete
    r = _linear_fit(P, paired, _hypothesis(paired, 'post:G2 - pre:G2 - (post:G1 - pre:G1)'))
    D = P[:, 1::2] - P[:, 0::2]
    U, V = D[:, :4], D[:, 4:]
    nu, nv = np.isfinite(U).sum(axis = 1), np.isfinite(V).sum(axis = 1)
    pooled = ((nu - 1) * np.nanvar(U, axis = 1, ddof = 1) + (nv - 1) * np.nanvar(V, axis = 1, ddof = 1)) / (nu + nv - 2)
    assert np.allclose(r['est'][:, 0], np.nanmean(V, axis = 1) - np.nanmean(U, axis = 1)) and np.array_equal(r['dfr'], nu + nv - 2)
    assert np.allclose(r['est'][:, 0] / np.sqrt(r['ssr'] / r['dfr'] * r['var']), (np.nanmean(V, axis = 1) - np.nanmean(U, axis = 1)) / np.sqrt(pooled * (1 / nu + 1 / nv)))
    hidden = _linear_fit(P, dict(paired, data = None), _hypothesis(paired, 'e'))  # without the pairing, the general least squares
    assert np.allclose(hidden['ssh'], _linear_fit(P, paired, _hypothesis(paired, 'e'))['ssh']) and np.allclose(hidden['ssr'], r['ssr'])
    assert _linear_fit(P, _design_matrix(pm, '~ s'))['dfr'].tolist() == [7] + [8] * 4  # subject alone leaves nothing to difference
    # a level seen only in subjects with no other sample: its column is absorbed, and the other levels are still compared within subjects
    tri = pd.DataFrame({'s': ['S0', 'S0', 'S1', 'S1', 'S2', 'S2', 'S3', 'S3', 'S4', 'S5', 'S6'], 'g': ['NAT', 'tumor'] * 4 + ['tumor', 'duct', 'duct']}, index = [f'y{i}' for i in range(11)])
    with pytest.warns(UserWarning, match = r"'g\[duct\]' only varies"):
        tdes = _design_matrix(tri, '~ s + g')
    with pytest.raises(ValueError, match = 'not estimable'):
        _hypothesis(tdes, ('g', 'duct', 'NAT'))
    T = rng.normal(size = (4, 11))
    hyp = _hypothesis(tdes, ('g', 'tumor', 'NAT'))
    fast, slow = _linear_fit(T, tdes, hyp), _linear_fit(T, dict(tdes, data = None), hyp)
    assert np.allclose(fast['est'], (T[:, 1:8:2] - T[:, 0:8:2]).mean(axis = 1)[:, None]) and np.allclose(fast['ssh'], slow['ssh']) and np.allclose(fast['ssr'], slow['ssr']) and fast['dfr'].tolist() == [3] * 4
    with pytest.raises(ValueError, match = 'goes in as those variables'):  # a group that merges a factor each subject keeps
        _design_matrix(pd.DataFrame({'s': list('AABBCCDDEE'), 'g': ['hi_c', 'hi_s', 'lo_c', 'lo_s'] * 2 + ['hi_c', 'hi_s']}), '~ s + g')
