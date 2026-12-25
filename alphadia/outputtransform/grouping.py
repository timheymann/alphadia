import heapq
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from alphadia.constants.keys import InferenceStrategy

PROTEIN_DELIMITER = ";"


def _group_and_parsimony(
    precursor_idx: NDArray[np.int64],
    precursor_ids: NDArray[Any],
    return_parsimony_groups: bool = False,
):
    """Function to group ids based on precursor indices and return groups & master ids as lists

    Parameters
    ----------
    precursor_idx : np.array[int]
        Array containing unique integer indices corresponding to each peptide precursor
    precursor_ids : np.array[str]
        Array of variable length semicolon separated str belonging to a given peptide precursor id

    Returns
    -------
    tuple
        Tuple containing two lists: ids and groups. Each list is ordered by precursor_idx

    """

    # reshape precursor indices and ids into a dictionary of ids linked to sets of precursors
    id_dict = {}
    for precursor, ids in zip(precursor_idx, precursor_ids, strict=True):
        for id in ids.split(";"):
            if id not in id_dict:
                id_dict[id] = set()
            id_dict[id].add(precursor)

    # perform greedy set cover on protein_dict: the id with the most precursors is the next master protein and takes
    # its precursors from all other ids. An id that loses all its precursors this way can join the group of the master.
    # The ids wait in a heap, the largest first and on a tie the one that came first in the input. An id only ever
    # loses precursors, so its entry in the heap can be too large but never too small: an entry that is out of date
    # goes back with its current size, and the first entry that is up to date is the largest id.
    position = {id: i for i, id in enumerate(id_dict)}
    ids_of_precursor = {}
    for id, precursors in id_dict.items():
        for precursor in precursors:
            ids_of_precursor.setdefault(precursor, []).append(id)
    heap = [(-len(precursors), position[id], id) for id, precursors in id_dict.items()]
    heapq.heapify(heap)

    id_group = []
    id_master = []
    precursor_set = []

    while heap:
        negative_size, _, query_id = heapq.heappop(heap)
        query_peptides = id_dict[query_id]
        if len(query_peptides) != -negative_size:
            if query_peptides:
                heapq.heappush(
                    heap, (-len(query_peptides), position[query_id], query_id)
                )
            continue
        del id_dict[query_id]

        # remove the query's precursors from all other ids
        depleted = []
        for precursor in query_peptides:
            for subject_protein in ids_of_precursor[precursor]:
                if subject_protein == query_id:
                    continue
                subject_peptides = id_dict[subject_protein]
                subject_peptides.discard(precursor)
                if not subject_peptides:
                    depleted.append(subject_protein)

        query_group = [query_id]
        if return_parsimony_groups:
            query_group += sorted(depleted, key=position.get)

        # save query to output lists
        id_group.append(query_group)
        id_master.append(query_id)
        precursor_set.append(query_peptides)

    # convert id_group sublists to semicolon separated strings
    id_group = [";".join(x) for x in id_group]

    # reshape output data and align with precursor dataframe input. Use dictionary for efficient ordering
    # TODO consider iterating over precursor_idx directly
    return_dict = {}
    for i, peptide_set in enumerate(precursor_set):
        for key in peptide_set:
            return_dict[key] = (id_master[i], id_group[i])

    # check that all precursors are found again
    if len(return_dict) != len(precursor_idx):
        raise ValueError(
            f"""Not all precursors were found in the output of the grouping function. {len(return_dict)} precursors were found, but {len(precursor_idx)} were expected."""
        )

    # check that all return_dict keys are unique. Assume same length and unique keys constitutes match to precursor_idx
    if len(return_dict) != len(set(return_dict.keys())):
        raise ValueError(
            """Not all precursors were found in the output of the grouping function.
            Duplicate precursors were found."""
        )

    # order by precursor index and return as lists
    # TODO look above, order by precursor_idx directly?
    return_dict_ordered = {key: return_dict[key] for key in precursor_idx}
    ids, groups = zip(*return_dict_ordered.values(), strict=True)

    return ids, groups


def parsimony_groups(
    pg: NDArray[Any],
    precursor_idx: NDArray[np.int64],
    count_mask: NDArray[np.bool_],
) -> NDArray[Any]:
    """Maximum-parsimony protein group of each row, for COUNTING protein groups like DIA-NN.

    The heuristic inference gives each precursor the set of master proteins it maps to, so a peptide shared by the
    masters A and B forms the group "A;B" next to "A" and "B", and counting distinct groups counts it twice (+15% on
    HEK, H032_E414). Here the precursors in ``count_mask`` (the reported ones: targets within the FDR) are covered
    greedily by proteins, the protein explaining most still-unexplained precursors first, proteins explaining the
    same precursors merged into one group; every precursor then belongs to exactly one group. Experiment-wide, as
    DIA-NN infers its groups. Quantification keeps the heuristic groups.

    Parameters
    ----------
    pg : array of str
        Protein group of each row (semicolon-separated proteins), as written by the inference.
    precursor_idx : array of int
        Precursor of each row; a precursor counts once however many runs hold it.
    count_mask : array of bool
        Rows whose precursors are covered.

    Returns
    -------
    array of str
        Parsimony group of each row whose ``pg`` occurs among the covered rows, "" otherwise.
    """
    pg = np.asarray(pg).astype(str)
    covered = pd.DataFrame(
        {"pg": pg[count_mask], "precursor_idx": np.asarray(precursor_idx)[count_mask]}
    ).drop_duplicates()
    weight = covered.groupby("pg").size()
    if not len(weight):
        return np.full(len(pg), "", dtype=object)
    sets = [frozenset(s.split(";")) for s in weight.index]
    w = weight.to_numpy()
    by_protein: dict[str, set[int]] = {}
    for i, s in enumerate(sets):
        for protein in s:
            by_protein.setdefault(protein, set()).add(i)
    merged: dict[frozenset, list[str]] = {}
    for protein, elements in by_protein.items():
        merged.setdefault(frozenset(elements), []).append(protein)
    candidates = [(elements, ";".join(sorted(p))) for elements, p in merged.items()]
    # lazy greedy set cover; ties go to the alphabetically first group, so the result is deterministic
    heap = [(-int(w[list(e)].sum()), name, k) for k, (e, name) in enumerate(candidates)]
    heapq.heapify(heap)
    left = set(range(len(sets)))
    group_of: dict[str, str] = {}
    while heap and left:
        neg, name, k = heapq.heappop(heap)
        cover = candidates[k][0] & left
        gain = int(w[list(cover)].sum()) if cover else 0
        if gain == 0:
            continue
        if gain < -neg:
            heapq.heappush(heap, (-gain, name, k))
            continue
        for i in cover:
            group_of[weight.index[i]] = name
        left -= cover
    return pd.Series(pg).map(group_of).fillna("").to_numpy(dtype=object)


def _unique_peptide_groups(
    precursor_idx: NDArray[np.int64],
    precursor_ids: NDArray[Any],
) -> tuple[list[str], list[str], list[bool]]:
    """Protein groups as PEAKS reports them: every precursor in one group, groups told apart by unique precursors.

    Reverse-engineered from PEAKS LFQ exports (ZenoTOF 8600 paper sets: human 200 / 500 SPD, three-species mix):
    the procedure reproduces 99.4-99.5% of PEAKS' groups with the same number of groups.

    1. Greedy cover: the protein holding most precursors that no protein has claimed yet claims them and founds a
       group (ties: the alphabetically first). A protein left with nothing joins the founder that took its last
       precursor.
    2. A precursor is unique when all proteins holding it are in one group. A protein is reported when it holds a
       unique precursor of its group, a group when one of its proteins is ("proteins with >= 1 unique peptide").
       A founder none of whose precursors is unique is reported only if some of its precursors are held by no
       reported group.
    3. A precursor held by one reported group is unique to it. A precursor held by several reported groups is
       shared: it is listed under the group that claimed it (if not reported: the largest reported group holding
       it) and flagged, so that the quantity of a group can be taken from its unique precursors alone, as PEAKS
       does. (PEAKS lists a shared peptide under one group by an internal protein score; which group does not
       affect the groups or their quantities.)

    Parameters
    ----------
    precursor_idx : np.array[int]
        Unique precursor indices
    precursor_ids : np.array[str]
        Semicolon-separated proteins (or genes) holding each precursor

    Returns
    -------
    tuple
        Three lists ordered like precursor_idx: founder of the group, group name (founder first, then the other
        reported proteins in alphabetical order, joined by ";"), and whether the precursor is unique to its group.
    """
    holders = [str(ids).split(";") for ids in precursor_ids]
    n = len(holders)
    if len(set(precursor_idx)) != n:
        raise ValueError("precursor_idx must be unique for protein grouping")
    members: dict[str, list[int]] = {}
    for i, ids in enumerate(holders):
        for protein in dict.fromkeys(ids):
            members.setdefault(protein, []).append(i)

    # 1. greedy cover with a lazy heap; `owner` holds the rank of the founder that claimed a precursor
    owner = np.full(n, -1, dtype=np.int64)
    founders: list[str] = []
    founder_of: dict[str, int] = {}
    heap = [(-len(v), protein) for protein, v in members.items()]
    heapq.heapify(heap)
    while heap:
        neg, protein = heapq.heappop(heap)
        free = [i for i in members[protein] if owner[i] < 0]
        if not free:
            founder_of[protein] = int(max(owner[i] for i in members[protein]))
        elif len(free) < -neg:
            heapq.heappush(heap, (-len(free), protein))
        else:
            founder_of[protein] = len(founders)
            owner[free] = len(founders)
            founders.append(protein)

    # 2. reported proteins and groups
    holder_groups = [{founder_of[p] for p in ids} for ids in holders]
    reported_proteins = {
        protein
        for protein, v in members.items()
        if any(len(holder_groups[i]) == 1 for i in v)
    }
    reported = {founder_of[p] for p in reported_proteins}
    owned: dict[int, list[int]] = {}
    for i, o in enumerate(owner):
        owned.setdefault(int(o), []).append(i)
    for rank in range(len(founders)):
        if rank not in reported and any(
            not (holder_groups[i] & reported) for i in owned.get(rank, [])
        ):
            reported.add(rank)
            reported_proteins.add(founders[rank])

    names: dict[int, str] = {}
    by_group: dict[int, list[str]] = {}
    for protein in reported_proteins:
        by_group.setdefault(founder_of[protein], []).append(protein)
    for rank in reported:
        others = sorted(p for p in by_group.get(rank, []) if p != founders[rank])
        names[rank] = ";".join([founders[rank], *others])

    # 3. one reported group per precursor
    masters, groups, unique = [], [], []
    for i in range(n):
        candidates = holder_groups[i] & reported
        rank = int(owner[i]) if int(owner[i]) in candidates else min(candidates)
        masters.append(founders[rank])
        groups.append(names[rank])
        unique.append(len(candidates) == 1)
    return masters, groups, unique


def perform_unique_peptide_grouping(
    psm_df: pd.DataFrame,
    holder_column: str = "pg",
    decoy_column: str = "decoy",
) -> pd.DataFrame:
    """Protein grouping as in PEAKS (see `_unique_peptide_groups`), targets and decoys grouped separately.

    Meant for the REPORTED precursors (within the precursor and protein FDR), as PEAKS infers its groups from the
    peptides it reports.

    Parameters
    ----------
    psm_df : pd.DataFrame
        Precursor table with the column "precursor_idx", the holder column and the decoy column.
    holder_column : str
        Column with the semicolon-separated proteins (or genes) holding each precursor: the library's list, or the
        heuristic protein group, which is that list reduced to the proteins that explain a precursor.
    decoy_column : str
        Column to use for decoy annotation. Defaults to "decoy".

    Returns
    -------
    pd.DataFrame :
        `psm_df` with the columns "pg_master", "pg" and "pg_unique" replaced: founder and name of the group of each
        precursor, and whether the precursor is held by this reported group only (shared precursors are not used
        for the quantity of a protein group).
    """
    first = ~psm_df.duplicated(subset=["precursor_idx"], keep="first")
    unique_psm_df = psm_df.loc[first, ["precursor_idx", holder_column, decoy_column]]

    parts = []
    for _, class_df in unique_psm_df.groupby(decoy_column, sort=True):
        masters, groups, unique = _unique_peptide_groups(
            class_df["precursor_idx"].to_numpy(),
            class_df[holder_column].astype(str).to_numpy(),
        )
        parts.append(
            pd.DataFrame(
                {
                    "precursor_idx": class_df["precursor_idx"].to_numpy(),
                    "pg_master": masters,
                    "pg": groups,
                    "pg_unique": unique,
                }
            )
        )

    kept = psm_df.drop(columns=["pg_master", "pg", "pg_unique"], errors="ignore")
    return kept.merge(pd.concat(parts), on="precursor_idx", how="left")
def _restrict_to_masters(annotation: str, masters: set[str]) -> str:
    """Drop the proteins of a protein annotation that are no master protein."""
    return PROTEIN_DELIMITER.join(
        sorted(set(annotation.split(PROTEIN_DELIMITER)) & masters)
    )


def _group_decoy_class(
    unique_psm_df: pd.DataFrame,
    genes_or_proteins: str,
    group: bool,
    return_parsimony_groups: bool,
) -> pd.DataFrame:
    """Perform parsimony and optional heuristic grouping within a single decoy class."""
    grouped_df = unique_psm_df.copy()
    grouped_df["pg_master"], grouped_df["pg"] = _group_and_parsimony(
        grouped_df["precursor_idx"].values,
        grouped_df[genes_or_proteins].values,
        return_parsimony_groups,
    )

    # heuristic grouping: from each initial precursor's protein ID set, filter out proteins that
    # are never master proteins within this decoy class
    if group:
        masters = set(grouped_df["pg_master"])
        grouped_df["pg"] = grouped_df[genes_or_proteins].apply(
            _restrict_to_masters, masters=masters
        )

    return grouped_df[["precursor_idx", "pg_master", "pg"]]


def perform_grouping(
    psm_df: pd.DataFrame,
    genes_or_proteins: str = "proteins",
    decoy_column: str = "decoy",
    group: bool = True,
    return_parsimony_groups: bool = False,
):
    """Highest level function for grouping proteins in precursor table

    Parameters
    ----------
    psm_df : pd.DataFrame
        Precursor table with columns "precursor_idx" and protein & decoy columns.
    genes_or_proteins : str
        Column to group proteins by. Defaults to "proteins".
    decoy_column : str
        Column to use for decoy annotation. Defaults to "decoy".
    group : bool
        Whether to group proteins. Defaults to True.

    Returns
    -------
    pd.DataFrame :
        Precursor table with grouped proteins

    """

    if genes_or_proteins not in ["genes", "proteins"]:
        raise ValueError("Selected column must be 'genes' or 'proteins'")

    # create non-duplicated view of precursor table
    unique_mask = ~psm_df.duplicated(subset=["precursor_idx"], keep="first")

    # make sure column is string and subset to relevant columns
    psm_df[genes_or_proteins] = psm_df[genes_or_proteins].astype(str)
    unique_psm_df = psm_df.loc[
        unique_mask, ["precursor_idx", genes_or_proteins, decoy_column]
    ]

    # group each decoy class independently so master proteins from targets and decoys
    # never leak into each other's heuristic protein groups
    unique_decoys = unique_psm_df[decoy_column].unique()
    if len(unique_decoys) == 1:
        unique_psm_df = _group_decoy_class(
            unique_psm_df,
            genes_or_proteins,
            group,
            return_parsimony_groups,
        )
    else:
        # handle case with multiple decoy classes
        target_mask = unique_psm_df[decoy_column] == 0
        decoy_mask = unique_psm_df[decoy_column] == 1

        target_df = _group_decoy_class(
            unique_psm_df[target_mask],
            genes_or_proteins,
            group,
            return_parsimony_groups,
        )
        decoy_df = _group_decoy_class(
            unique_psm_df[decoy_mask],
            genes_or_proteins,
            group,
            return_parsimony_groups,
        )

        unique_psm_df = pd.concat([target_df, decoy_df])

    return psm_df.merge(unique_psm_df, on="precursor_idx", how="left")


def count_library_peptides_per_annotation(
    library_precursor_df: pd.DataFrame, group_level: str
) -> pd.DataFrame:
    """Count the peptides of the library for each protein annotation, the targets and the decoys apart.

    The protein FDR needs only these counts, so the library does not stay in memory during the output.

    The decoys are counted under their own annotation. Decoys that alphaDIA generates keep the annotation of their
    target, but the decoys of a library that brings its own can be annotated differently, for example with the
    proteins of a reversed proteome.

    Parameters
    ----------
    library_precursor_df : pd.DataFrame
        Library precursors with the columns `decoy`, `sequence` and `group_level`.
    group_level : str
        Column of the protein annotation, `proteins` or `genes`.

    Returns
    -------
    pd.DataFrame
        One row per annotation of the targets and of the decoys, with the columns `annotation`, `decoy` and
        `library_peptides`.
    """
    return (
        library_precursor_df.groupby([group_level, "decoy"], observed=True)["sequence"]
        .nunique()
        .rename_axis(["annotation", "decoy"])
        .rename("library_peptides")
        .reset_index()
        .astype({"annotation": str})
    )


def count_library_peptides_per_group(
    psm_df: pd.DataFrame,
    annotation_count_df: pd.DataFrame,
    inference_strategy: str,
) -> pd.DataFrame:
    """Count for each protein group of `psm_df` the library peptides of its class that can belong to it.

    A library peptide is given its group by the rule that formed the groups of `psm_df`, so the identified peptides of
    a group and its library peptides count the same thing:

    - library: the peptides with the protein annotation of the group.
    - maximum_parsimony: the peptides of the master protein.
    - heuristic: the peptides whose proteins, restricted to the master proteins, are the proteins of the group. The
      group A;B of the peptides shared by A and B holds the shared peptides only, not all peptides of A and of B.

    Targets and decoys are grouped apart, so they have their own master proteins. A target group is held against
    the target peptides of the library and a decoy group against the decoy peptides, so the decoys of a library need
    not carry the protein names of the targets.

    Parameters
    ----------
    psm_df : pd.DataFrame
        Precursors after `apply_protein_inference`, with the columns `pg`, `pg_master` and `decoy`.
    annotation_count_df : pd.DataFrame
        Result of `count_library_peptides_per_annotation`.
    inference_strategy : str
        The `InferenceStrategy` that formed the groups of `psm_df`.

    Returns
    -------
    pd.DataFrame
        The columns `pg`, `decoy` and `library_peptides`. It can hold groups that are not in `psm_df`.
    """
    counts = []
    for decoy, class_df in psm_df.groupby("decoy"):
        # library strategy: the annotation is the group
        members = annotation_count_df.loc[
            annotation_count_df["decoy"] == decoy, ["annotation", "library_peptides"]
        ]
        if inference_strategy == InferenceStrategy.HEURISTIC:
            members = members.assign(
                annotation=members["annotation"].apply(
                    _restrict_to_masters, masters=set(class_df["pg_master"])
                )
            )
        elif inference_strategy == InferenceStrategy.MAXIMUM_PARSIMONY:
            # a gene annotation repeats the gene of two isoforms, which counts once
            members = members.assign(
                annotation=members["annotation"].str.split(PROTEIN_DELIMITER).map(set)
            ).explode("annotation")
        counts.append(
            members.groupby("annotation")["library_peptides"]
            .sum()
            .rename_axis("pg")
            .reset_index()
            .assign(decoy=decoy)
        )
    return pd.concat(counts, ignore_index=True)
