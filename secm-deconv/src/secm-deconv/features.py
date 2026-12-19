from __future__ import annotations

import bisect
import itertools
from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d

from .io import open_text, read_manifest, save_bundle, sha256


DEFAULT_LENGTH_EDGES = (1, 51, 101, 121, 141, 161, 181, 201, 251, 351, 501, 651, 1001)
DEFAULT_GC_EDGES = (0.0, 0.30, 0.40, 0.50, 0.60, 0.70, 1.0000001)


class IneligibleFragment(ValueError):
    """A valid BED row that cannot be represented by the fitted vocabulary."""


def reverse_complement(sequence):
    return sequence.translate(str.maketrans("ACGTN", "TGCAN"))[::-1]


class IndexedFasta:
    """Small random-access FASTA reader backed by a samtools-compatible .fai."""

    def __init__(self, path):
        path = Path(path)
        if path.suffix == ".gz":
            raise ValueError("use an uncompressed FASTA with a matching .fai")
        if not path.exists() or not Path(str(path) + ".fai").exists():
            raise FileNotFoundError("FASTA and matching .fai are required")
        self.path = path
        self.handle = open(path, "rb")
        self.index = {}
        with open_text(str(path) + ".fai") as handle:
            for line in handle:
                fields = line.split()
                self.index[fields[0]] = tuple(map(int, fields[1:5]))
        self.tile_size = 1024 * 1024

    @lru_cache(maxsize=16)
    def tile(self, chrom, tile_index):
        size, offset, line_bases, line_width = self.index[chrom]
        start = tile_index * self.tile_size
        end = min(size, start + self.tile_size)
        first = offset + start // line_bases * line_width + start % line_bases
        last = offset + (end - 1) // line_bases * line_width + (end - 1) % line_bases
        self.handle.seek(first)
        sequence = b"".join(self.handle.read(last - first + 1).split()).decode("ascii").upper()
        if len(sequence) != end - start:
            raise ValueError("FASTA and .fai do not agree")
        return sequence

    def fetch(self, chrom, start, end):
        if chrom not in self.index or start < 0 or end <= start or end > self.index[chrom][0]:
            return None
        chunks = []
        while start < end:
            tile_index = start // self.tile_size
            stop = min(end, (tile_index + 1) * self.tile_size)
            tile = self.tile(chrom, tile_index)
            offset = start % self.tile_size
            chunks.append(tile[offset:offset + stop - start])
            start = stop
        return "".join(chunks)

    def close(self):
        self.handle.close()
        self.tile.cache_clear()


def bed_fragments(path):
    with open_text(path) as handle:
        for line_number, line in enumerate(handle, 1):
            text = line.strip()
            if not text or text.startswith(("#", "track ", "browser ")):
                continue
            fields = text.split()
            if fields[0].lower() in {"chrom", "chromosome"}:
                continue
            try:
                start, end = int(fields[1]), int(fields[2])
            except (IndexError, ValueError) as exc:
                raise ValueError(f"{path}:{line_number}: invalid BED row") from exc
            if start < 0 or end <= start:
                raise ValueError(f"{path}:{line_number}: invalid coordinates")
            yield fields, start, end


def is_autosome(chrom):
    value = chrom[3:] if chrom.startswith("chr") else chrom
    return value in {str(i) for i in range(1, 23)}


def _chrom_key(chrom):
    return chrom[3:] if chrom.startswith("chr") else chrom


class WPSCenterIndex:
    """Chromosome-indexed WPS centers loaded once and queried by binary search."""

    def __init__(self, path, center_column=7):
        self.path = Path(path)
        if not self.path.exists():
            raise FileNotFoundError(self.path)
        grouped = {}
        seen = set()
        current = None
        values = []
        column = int(center_column) - 1
        with open_text(self.path) as handle:
            for line_number, line in enumerate(handle, 1):
                if not line.strip() or line.startswith(("#", "track ", "browser ")):
                    continue
                fields = line.split()
                try:
                    chrom = _chrom_key(fields[0])
                    center = int(fields[column]) if len(fields) > column else (int(fields[1]) + int(fields[2]) - 1) // 2
                except (IndexError, ValueError) as exc:
                    raise ValueError(f"{path}:{line_number}: invalid WPS BED row") from exc
                if chrom not in {str(i) for i in range(1, 23)}:
                    continue
                if current is None:
                    current = chrom
                if chrom != current:
                    if chrom in seen:
                        raise ValueError("WPS BED must be grouped by chromosome")
                    array = np.asarray(values, dtype=np.int64)
                    if len(array) and np.any(array[1:] < array[:-1]):
                        array.sort()
                    grouped[current] = array
                    seen.add(current)
                    current, values = chrom, []
                values.append(center)
        if current is not None:
            array = np.asarray(values, dtype=np.int64)
            if len(array) and np.any(array[1:] < array[:-1]):
                array.sort()
            grouped[current] = array
        self.centers = {}
        self.centers.update(grouped)

    def nearest_distance(self, chrom, position):
        values = self.centers.get(_chrom_key(chrom))
        if values is None or len(values) == 0:
            return None
        index = int(np.searchsorted(values, position))
        candidates = []
        if index:
            candidates.append(abs(position - int(values[index - 1])))
        if index < len(values):
            candidates.append(abs(position - int(values[index])))
        return min(candidates)


def _fmt_center(value):
    return f"{value:.2f}".rstrip("0").rstrip(".")


@dataclass(frozen=True)
class FeatureSpec:
    """Serializable contract for one mutually exclusive feature vocabulary."""

    length_edges: tuple[int, ...]
    motif_k: int
    autosomes_only: bool
    labels: tuple[str, ...]
    schema_version: int = 3
    feature_profile: str = "legacy_length_motif"
    motif_orientation: str = "left inward; reverse-complemented right inward"
    fasta: str | None = None
    fasta_fai_sha256: str | None = None
    length_centers: tuple[float, ...] = ()
    length_lower: int = 45
    length_upper: int = 405
    period_bp: float | None = None
    phase_bp: float | None = None
    center_learning: str | None = None
    gc_edges: tuple[float, ...] = ()
    gc_source: str = "none"
    gc_column: int | None = None
    wps_path: str | None = None
    wps_sha256: str | None = None
    wps_center_column: int = 7
    wps_edge_low: int | None = None
    wps_edge_high: int | None = None
    wps_right_endpoint: str = "BED end - 1"
    wps_reference_status: str | None = None
    length_bandwidth_bp: float = 0.0
    length_conditional_shrinkage: float = 0.0
    cut_encoder_path: str | None = None
    cut_encoder_sha256: str | None = None
    cut_training_patients: tuple[str,...] = ()
    cut_training_stages: tuple[str,...] = ()
    cut_score_bins: int = 4

    @classmethod
    def create(cls, length_edges, motif_k, include_non_autosomes=False):
        edges = tuple(int(x) for x in length_edges)
        if not edges or edges[0] != 1 or any(a >= b for a, b in zip(edges, edges[1:])):
            raise ValueError("length edges must start at 1 and be strictly increasing")
        if motif_k not in {0, 1, 2}:
            raise ValueError("motif_k must be 0, 1, or 2")
        motifs = tuple("".join(x) for x in itertools.product("ACGT", repeat=motif_k))
        labels = []
        for i, left in enumerate(edges):
            length_label = f"L{left}_{edges[i+1]-1}" if i + 1 < len(edges) else f"L{left}_inf"
            if motif_k:
                labels.extend(f"{length_label}|{a}|{b}" for a in motifs for b in motifs)
                labels.append(f"{length_label}|UNKNOWN")
            else:
                labels.append(length_label)
        return cls(edges, motif_k, not include_non_autosomes, tuple(labels))

    @classmethod
    def create_periodic_gc(cls, centers, gc_edges=DEFAULT_GC_EDGES, gc_column=4,
                           include_non_autosomes=False, period_bp=None, phase_bp=None,
                           wps_path=None, wps_center_column=7, wps_edge_low=63,
                           wps_edge_high=103, wps_sha256_value=None,
                           wps_reference_status="exploratory"):
        centers = tuple(float(x) for x in centers)
        if not centers or any(a >= b for a, b in zip(centers, centers[1:])):
            raise ValueError("periodic length centers must be nonempty and strictly increasing")
        edges = tuple(float(x) for x in gc_edges)
        if len(edges) < 2 or edges[0] != 0 or any(a >= b for a, b in zip(edges, edges[1:])) or edges[-1] <= 1:
            raise ValueError("GC edges must start at 0, increase, and end above 1")
        if int(gc_column) < 1:
            raise ValueError("GC column is one-based and must be positive")
        profile = "periodic_length_gc_wps" if wps_path else "periodic_length_gc"
        if wps_path and wps_reference_status not in {"exploratory", "independent"}:
            raise ValueError("WPS reference status must be exploratory or independent")
        wps_states = 3 if wps_path else 1
        length_names = ["L_lt45"] + [f"L_peak{i:02d}_{_fmt_center(x)}" for i, x in enumerate(centers)] + ["L_gt405"]
        labels = []
        for length_name in length_names:
            for gc_index in range(len(edges) - 1):
                gc_name = f"GC{edges[gc_index]:.2f}_{min(edges[gc_index+1], 1.0):.2f}"
                for wps_state in range(wps_states):
                    suffix = f"|WPS{wps_state}" if wps_path else ""
                    labels.append(f"{length_name}|{gc_name}{suffix}")
        resolved = str(Path(wps_path).resolve()) if wps_path else None
        return cls((), 0, not include_non_autosomes, tuple(labels),
                   feature_profile=profile, length_centers=centers,
                   period_bp=None if period_bp is None else float(period_bp),
                   phase_bp=None if phase_bp is None else float(phase_bp),
                   center_learning="reference libraries only; equal libraries within source; equal maternal/embryo sources",
                   gc_edges=edges, gc_source="bed_column", gc_column=int(gc_column),
                   wps_path=resolved,
                   wps_sha256=(wps_sha256_value or sha256(resolved)) if resolved else None,
                   wps_center_column=int(wps_center_column),
                   wps_edge_low=int(wps_edge_low) if resolved else None,
                   wps_edge_high=int(wps_edge_high) if resolved else None,
                   wps_reference_status=wps_reference_status if resolved else None)

    @classmethod
    def create_continuous_gc(cls, gc_edges=DEFAULT_GC_EDGES, gc_column=4,
                             include_non_autosomes=False, wps_path=None,
                             wps_center_column=7, wps_edge_low=63, wps_edge_high=103,
                             wps_sha256_value=None, wps_reference_status="exploratory",
                             bandwidth_bp=0.0, conditional_shrinkage=0.0,
                             cut_encoder_path=None,cut_score_bins=4):
        if not np.isfinite(bandwidth_bp) or bandwidth_bp < 0:
            raise ValueError("length bandwidth must be finite and nonnegative; 0 disables Gaussian smoothing")
        if not np.isfinite(conditional_shrinkage) or conditional_shrinkage < 0:
            raise ValueError("length conditional shrinkage must be finite and nonnegative")
        parent = cls.create_periodic_gc(
            range(1, 600), gc_edges, gc_column, include_non_autosomes,
            wps_path=wps_path, wps_center_column=wps_center_column,
            wps_edge_low=wps_edge_low, wps_edge_high=wps_edge_high,
            wps_sha256_value=wps_sha256_value, wps_reference_status=wps_reference_status)
        stride = (len(parent.gc_edges)-1) * (3 if wps_path else 1)
        labels = tuple(f"L_exact{length}|" + parent.labels[stride+i].split('|',1)[1]
                       for length in range(1,600) for i in range(stride))
        cut_metadata={}
        if cut_encoder_path:
            import json
            from .cut_sequence import CutEncoder
            cut=CutEncoder(cut_encoder_path).model
            if not isinstance(cut_score_bins,int) or not 2<=cut_score_bins<=16:
                raise ValueError('cut-score-bins must be an integer from 2 to 16')
            labels=tuple(label+f'|CUT{c}' for label in labels for c in range(cut_score_bins+1))
            cut_metadata=dict(cut_encoder_path=str(Path(cut_encoder_path).resolve()),
                cut_encoder_sha256=sha256(cut_encoder_path),
                cut_training_patients=tuple(cut['training_patients']),
                cut_training_stages=tuple(cut['embryo_stages']),cut_score_bins=cut_score_bins)
        return replace(parent, schema_version=5 if cut_encoder_path else 4,
            feature_profile="continuous_length_gc_wps" if wps_path else "continuous_length_gc",
            labels=labels, length_centers=(), length_lower=1, length_upper=599,
            center_learning="exact integer length sufficient statistics; reference-only Gaussian likelihood regularization",
            length_bandwidth_bp=float(bandwidth_bp),
            length_conditional_shrinkage=float(conditional_shrinkage),**cut_metadata)

    @classmethod
    def from_dict(cls, value):
        required = {"length_edges", "motif_k", "autosomes_only", "labels"}
        if not required.issubset(value):
            raise ValueError(f"feature specification requires {sorted(required)}")
        profile = value.get("feature_profile", "legacy_length_motif")
        if profile == "joint_score":
            labels = tuple(value['labels'])
            if not 8 <= len(labels) <= 256 or labels != tuple(f'JOINT_SCORE{i:03d}' for i in range(len(labels))):
                raise ValueError('invalid joint score vocabulary')
            return replace(cls.create([1], 0), feature_profile='joint_score', labels=labels)
        if profile == "legacy_length_motif":
            canonical = cls.create(value["length_edges"], int(value["motif_k"]),
                                   include_non_autosomes=not bool(value["autosomes_only"]))
            if tuple(value["labels"]) != canonical.labels:
                raise ValueError("stored feature labels do not match the declared feature specification")
            return replace(canonical, schema_version=int(value.get("schema_version", 1)),
                           motif_orientation=value.get("motif_orientation", canonical.motif_orientation),
                           fasta=value.get("fasta"), fasta_fai_sha256=value.get("fasta_fai_sha256"))
        if profile in {"continuous_length_gc", "continuous_length_gc_wps"}:
            canonical = cls.create_continuous_gc(
                value["gc_edges"],value["gc_column"],
                include_non_autosomes=not bool(value["autosomes_only"]),
                wps_path=value.get("wps_path") if profile.endswith("_wps") else None,
                wps_center_column=value.get("wps_center_column",7),
                wps_edge_low=value.get("wps_edge_low",63),wps_edge_high=value.get("wps_edge_high",103),
                wps_sha256_value=value.get("wps_sha256"),
                wps_reference_status=value.get("wps_reference_status","exploratory"),
                bandwidth_bp=value["length_bandwidth_bp"],
                conditional_shrinkage=value["length_conditional_shrinkage"],
                cut_encoder_path=value.get('cut_encoder_path'),cut_score_bins=value.get('cut_score_bins',4))
            if value.get('cut_encoder_path') and (canonical.cut_encoder_sha256!=value.get('cut_encoder_sha256') or
                canonical.cut_training_patients!=tuple(value.get('cut_training_patients',())) or
                canonical.cut_training_stages!=tuple(value.get('cut_training_stages',()))):
                raise ValueError('cut encoder metadata/hash changed')
            if tuple(value["labels"]) != canonical.labels:
                raise ValueError("continuous feature labels do not match exact-length vocabulary")
            if value.get("length_lower",1)!=1 or value.get("length_upper",599)!=599:
                raise ValueError("continuous profile requires 1..599 bp")
            return replace(canonical,fasta=value.get("fasta"),fasta_fai_sha256=value.get("fasta_fai_sha256"))
        if profile not in {"periodic_length_gc", "periodic_length_gc_wps"}:
            raise ValueError(f"unknown feature profile {profile!r}")
        canonical = cls.create_periodic_gc(
            value["length_centers"], value["gc_edges"], value["gc_column"],
            include_non_autosomes=not bool(value["autosomes_only"]),
            period_bp=value.get("period_bp"), phase_bp=value.get("phase_bp"),
            wps_path=value.get("wps_path") if profile.endswith("_wps") else None,
            wps_center_column=value.get("wps_center_column", 7),
            wps_edge_low=value.get("wps_edge_low", 63), wps_edge_high=value.get("wps_edge_high", 103),
            wps_sha256_value=value.get("wps_sha256"),
            wps_reference_status=value.get("wps_reference_status", "exploratory"))
        if tuple(value["labels"]) != canonical.labels:
            raise ValueError("stored feature labels do not match the declared feature specification")
        return replace(canonical, schema_version=int(value.get("schema_version", 3)),
                       center_learning=value.get("center_learning", canonical.center_learning),
                       fasta=value.get("fasta"), fasta_fai_sha256=value.get("fasta_fai_sha256"),
                       wps_right_endpoint=value.get("wps_right_endpoint", canonical.wps_right_endpoint))

    def with_reference(self, fasta_path):
        if not fasta_path:
            return replace(self, fasta=None, fasta_fai_sha256=None)
        resolved = str(Path(fasta_path).resolve())
        return replace(self, fasta=resolved, fasta_fai_sha256=sha256(resolved + ".fai"))

    def to_dict(self):
        answer = {
            "schema_version": self.schema_version, "feature_profile": self.feature_profile,
            "length_edges": list(self.length_edges), "motif_k": self.motif_k,
            "autosomes_only": self.autosomes_only, "labels": list(self.labels),
            "motif_orientation": self.motif_orientation, "fasta": self.fasta,
            "fasta_fai_sha256": self.fasta_fai_sha256,
            "length_centers": list(self.length_centers), "length_lower": self.length_lower,
            "length_upper": self.length_upper, "period_bp": self.period_bp,
            "phase_bp": self.phase_bp, "center_learning": self.center_learning,
            "gc_edges": list(self.gc_edges), "gc_source": self.gc_source,
            "gc_column": self.gc_column, "wps_path": self.wps_path,
            "wps_sha256": self.wps_sha256, "wps_center_column": self.wps_center_column,
            "wps_edge_low": self.wps_edge_low, "wps_edge_high": self.wps_edge_high,
            "wps_right_endpoint": self.wps_right_endpoint,
            "wps_reference_status": self.wps_reference_status,
        }
        if self.feature_profile.startswith("continuous_length_"):
            answer.update(length_bandwidth_bp=self.length_bandwidth_bp,
                          length_conditional_shrinkage=self.length_conditional_shrinkage)
        if self.cut_encoder_path:
            answer.update(cut_encoder_path=self.cut_encoder_path,cut_encoder_sha256=self.cut_encoder_sha256,
                cut_training_patients=list(self.cut_training_patients),cut_training_stages=list(self.cut_training_stages),
                cut_score_bins=self.cut_score_bins)
        return answer

    @property
    def motif_states(self):
        return 4 ** self.motif_k

    @property
    def categories_per_length_bin(self):
        return self.motif_states ** 2 + 1 if self.motif_k else 1


class FeatureEncoder:
    """Map one BED fragment to exactly one FeatureSpec category."""

    def __init__(self, spec: FeatureSpec, fasta: IndexedFasta | None = None,
                 wps: WPSCenterIndex | None = None):
        self.spec = spec
        self.fasta = fasta
        self.wps = wps
        self.cut=None
        if spec.cut_encoder_path:
            from .cut_sequence import CutEncoder
            if fasta is None:raise ValueError('cut sequence encoder requires FASTA')
            self.cut=CutEncoder(spec.cut_encoder_path,spec.cut_encoder_sha256)
            if sha256(str(fasta.path)+'.fai')!=self.cut.model['fasta_fai_sha256']:
                raise ValueError('cut encoder FASTA index differs from extraction FASTA')
        if spec.motif_k and fasta is None:
            raise ValueError("FASTA is required when motif_k > 0")
        if spec.feature_profile.endswith("_wps") and wps is None:
            raise ValueError("the fitted WPS reference is required for this feature profile")

    @staticmethod
    def _encode_motif(sequence):
        value = 0
        for base in sequence:
            value = 4 * value + "ACGT".index(base)
        return value

    def _periodic_length_index(self, length):
        if length < self.spec.length_lower:
            return 0
        if length > self.spec.length_upper:
            return len(self.spec.length_centers) + 1
        centers = self.spec.length_centers
        position = bisect.bisect_left(centers, length)
        if position == 0:
            nearest = 0
        elif position == len(centers):
            nearest = len(centers) - 1
        else:
            nearest = position - 1 if length - centers[position - 1] <= centers[position] - length else position
        return 1 + nearest

    def _gc_index(self, chrom, start, end, fields):
        if self.spec.gc_source == "bed_column":
            column = self.spec.gc_column - 1
            try:
                value = float(fields[column])
            except (IndexError, TypeError, ValueError) as exc:
                raise IneligibleFragment(f"missing or invalid GC value in BED column {self.spec.gc_column}") from exc
        else:
            sequence = self.fasta.fetch(chrom, start, end) if self.fasta else None
            if not sequence or any(base not in "ACGT" for base in sequence):
                raise IneligibleFragment("fragment sequence is unavailable for GC encoding")
            value = (sequence.count("G") + sequence.count("C")) / len(sequence)
        if not np.isfinite(value) or value < 0 or value > 1:
            raise IneligibleFragment("fragment GC must be within [0,1]")
        index = bisect.bisect_right(self.spec.gc_edges, value) - 1
        return min(max(index, 0), len(self.spec.gc_edges) - 2)

    def _encode_base(self, chrom, start, end, fields=None):
        if end <= start:
            raise ValueError("fragment end must be greater than start")
        if self.spec.feature_profile == "legacy_length_motif":
            length_index = bisect.bisect_right(self.spec.length_edges, end - start) - 1
            if length_index < 0:
                raise ValueError("fragment length falls below the first configured edge")
            k = self.spec.motif_k
            if k == 0:
                return length_index
            states = self.spec.motif_states
            left = self.fasta.fetch(chrom, start, start + k)
            right = self.fasta.fetch(chrom, end - k, end)
            offset = length_index * self.spec.categories_per_length_bin
            if left is None or right is None or any(base not in "ACGT" for base in left + right):
                return offset + states * states
            return offset + self._encode_motif(left) * states + self._encode_motif(reverse_complement(right))

        if self.spec.feature_profile.startswith("continuous_length_"):
            if not 1 <= end-start < 600:
                raise IneligibleFragment("continuous length likelihood requires 1 <= length < 600")
            length_index = end-start-1
        else:
            length_index = self._periodic_length_index(end - start)
        gc_index = self._gc_index(chrom, start, end, fields)
        code = length_index * (len(self.spec.gc_edges) - 1) + gc_index
        if self.spec.feature_profile.endswith("_wps"):
            distances = (self.wps.nearest_distance(chrom, start),
                         self.wps.nearest_distance(chrom, end - 1))
            if any(value is None for value in distances):
                raise IneligibleFragment("no WPS centers are available for this chromosome")
            hits = sum(self.spec.wps_edge_low <= value <= self.spec.wps_edge_high for value in distances)
            code = code * 3 + hits
        return code

    def encode(self,chrom,start,end,fields=None):
        code=self._encode_base(chrom,start,end,fields)
        if self.cut is None:return code
        return code*(self.spec.cut_score_bins+1)+int(self.cut_codes([(fields or [chrom],start,end)])[0])

    def cut_codes(self,records):
        from .cut_sequence import sequences,triplets
        seq=sequences(self.fasta,records);valid=(seq<4).all(axis=(1,2))
        out=np.full(len(records),self.spec.cut_score_bins,int)
        if valid.any():
            score=self.cut.predict(triplets(seq[valid]))
            out[valid]=np.minimum((score*self.spec.cut_score_bins).astype(int),self.spec.cut_score_bins-1)
        return out

    def label(self, chrom, start, end, fields=None):
        return self.spec.labels[self.encode(chrom, start, end, fields)]


def _reference_length_profile(manifest, autosomes_only=True):
    x = np.arange(20, 401, dtype=float)
    by_source = {"maternal_reference": [], "embryo_reference": []}
    for row in manifest:
        if row["role"] not in by_source:
            continue
        counts = np.zeros(len(x), dtype=float)
        for fields, start, end in bed_fragments(row["bed"]):
            if autosomes_only and not is_autosome(fields[0]):
                continue
            length = min(400, max(20, end - start))
            counts[length - 20] += 1
        if counts.sum() == 0:
            raise ValueError(f"{row['sample']}: no reference fragments for periodic-center learning")
        by_source[row["role"]].append(counts / counts.sum())
    if not by_source["maternal_reference"] or not by_source["embryo_reference"]:
        raise ValueError("periodic length learning requires maternal and embryo reference libraries")
    return x, np.mean([np.mean(by_source[key], axis=0) for key in by_source], axis=0)


def learn_periodic_centers(manifest, autosomes_only=True, low=50, phase_high=155, extend_high=397):
    """Learn a regular ~10-bp comb using reference libraries only."""
    x, profile = _reference_length_profile(manifest, autosomes_only)
    fine = gaussian_filter1d(profile, 0.8, mode="nearest")
    envelope = gaussian_filter1d(profile, 5.0, mode="nearest")
    residual = (fine - envelope) / np.sqrt(np.maximum(envelope, 1e-8))
    best = None
    for period in np.arange(9.5, 11.51, 0.05):
        for phase in np.arange(0.0, period, 0.1):
            k0 = int(np.ceil((low - phase) / period))
            k1 = int(np.floor((phase_high - phase) / period))
            centers = phase + np.arange(k0, k1 + 1) * period
            values = np.interp(centers, x, residual)
            candidate = (values.mean() - 0.15 * values.std(), -abs(period - 10.0), period, phase)
            if best is None or candidate > best:
                best = candidate
    _, _, period, phase = best
    k0 = int(np.ceil((low - phase) / period))
    k1 = int(np.floor((extend_high - phase) / period))
    centers = phase + np.arange(k0, k1 + 1) * period
    return centers, float(period), float(phase)


class FeatureExtractor:
    """Apply one FeatureEncoder consistently to every library in a manifest."""

    def __init__(self, spec: FeatureSpec, fasta_path=None, *, fitted=False,
                 wps_path=None):
        resolved_fasta = fasta_path or (spec.fasta if fitted else None)
        if spec.motif_k and not resolved_fasta:
            raise ValueError("FASTA is required when motif_k > 0")
        if fitted and resolved_fasta and spec.fasta_fai_sha256:
            if sha256(str(resolved_fasta) + ".fai") != spec.fasta_fai_sha256:
                raise ValueError("FASTA index differs from the fitted feature encoder")
        self.fasta = IndexedFasta(resolved_fasta) if resolved_fasta else None
        self.spec = spec if fitted else spec.with_reference(fasta_path)
        resolved_wps = wps_path or spec.wps_path
        if spec.feature_profile.endswith("_wps"):
            if not resolved_wps:
                raise ValueError("the fitted WPS reference is required for this feature profile")
            if spec.wps_sha256 and sha256(resolved_wps) != spec.wps_sha256:
                raise ValueError("WPS reference differs from the fitted feature encoder")
        self.wps = (WPSCenterIndex(resolved_wps, spec.wps_center_column)
                    if resolved_wps else None)
        self.encoder = FeatureEncoder(self.spec, self.fasta, self.wps)

    def close(self):
        if self.fasta:
            self.fasta.close()

    def count_bed(self, path):
        counts = np.zeros(len(self.spec.labels), dtype=np.int64)
        all_rows = unknown = excluded = 0
        for fields, start, end, feature in encoded_bed_fragments(path,self.encoder):
            all_rows += 1
            chrom = fields[0]
            if self.spec.autosomes_only and not is_autosome(chrom):
                continue
            if feature is None:
                excluded += 1
                continue
            counts[feature] += 1
            unknown += int(self.spec.labels[feature].endswith("UNKNOWN"))
            if self.spec.cut_encoder_path:unknown+=int(feature%(self.spec.cut_score_bins+1)==self.spec.cut_score_bins)
        return counts, all_rows, unknown, excluded

    def extract_manifest(self, manifest_path, output_directory):
        manifest = read_manifest(manifest_path)
        validate_cut_manifest(self.spec,manifest)
        matrix, qc = [], []
        for row in manifest:
            row["bed_sha256"] = sha256(row["bed"])
            counts, all_rows, unknown, excluded = self.count_bed(row["bed"])
            if counts.sum() == 0:
                raise ValueError(f"{row['sample']}: no eligible fragments")
            matrix.append(counts)
            qc.append([row["sample"], all_rows, int(counts.sum()), unknown, excluded])
        save_bundle(output_directory, matrix, manifest, self.spec.to_dict(), qc)


# Backward-compatible functional API used by existing scripts and notebooks.
def build_spec(length_edges, motif_k, include_non_autosomes=False):
    return FeatureSpec.create(length_edges, motif_k, include_non_autosomes).to_dict()


def category(chrom, start, end, spec, fasta=None, fields=None, wps=None):
    value = spec if isinstance(spec, FeatureSpec) else FeatureSpec.from_dict(spec)
    return FeatureEncoder(value, fasta, wps).encode(chrom, start, end, fields)


def extract(manifest_path, output_directory, fasta_path=None, motif_k=0,
            length_edges=DEFAULT_LENGTH_EDGES, include_non_autosomes=False,
            feature_profile="legacy", gc_column=4, wps_peaks=None,
            wps_center_column=7, wps_edge_low=63, wps_edge_high=103,
            wps_reference_status="exploratory", length_bandwidth_bp=0.0,
            length_conditional_shrinkage=0.0,cut_encoder_path=None,cut_score_bins=4):
    if cut_encoder_path and feature_profile not in {'continuous-gc','continuous-gc-wps'}:
        raise ValueError('cut encoder requires continuous-gc or continuous-gc-wps')
    if feature_profile == "legacy":
        spec = FeatureSpec.create(length_edges, motif_k, include_non_autosomes)
    elif feature_profile in {"periodic-gc", "periodic-gc-wps"}:
        manifest = read_manifest(manifest_path)
        centers, period, phase = learn_periodic_centers(manifest, not include_non_autosomes)
        if feature_profile.endswith("wps") and not wps_peaks:
            raise ValueError("--wps-peaks is required for periodic-gc-wps")
        spec = FeatureSpec.create_periodic_gc(
            centers, DEFAULT_GC_EDGES, gc_column, include_non_autosomes,
            period, phase, wps_peaks if feature_profile.endswith("wps") else None,
            wps_center_column, wps_edge_low, wps_edge_high,
            wps_reference_status=wps_reference_status)
    elif feature_profile in {"continuous-gc", "continuous-gc-wps"}:
        if motif_k:
            raise ValueError("continuous profiles do not yet include a cut-sequence likelihood")
        if feature_profile.endswith("wps") and not wps_peaks:
            raise ValueError("--wps-peaks is required for continuous-gc-wps")
        spec=FeatureSpec.create_continuous_gc(
            DEFAULT_GC_EDGES,gc_column,include_non_autosomes,
            wps_peaks if feature_profile.endswith("wps") else None,
            wps_center_column,wps_edge_low,wps_edge_high,
            wps_reference_status=wps_reference_status,bandwidth_bp=length_bandwidth_bp,
            conditional_shrinkage=length_conditional_shrinkage,
            cut_encoder_path=cut_encoder_path,cut_score_bins=cut_score_bins)
    else:
        raise ValueError(f"unknown feature profile {feature_profile!r}")
    extractor = FeatureExtractor(spec, fasta_path)
    try:
        extractor.extract_manifest(manifest_path, output_directory)
    finally:
        extractor.close()


def transform(manifest_path, output_directory, feature_spec, fasta_path=None,
              wps_path=None):
    """Encode new libraries with a frozen, previously fitted FeatureSpec."""
    spec = (feature_spec if isinstance(feature_spec, FeatureSpec)
            else FeatureSpec.from_dict(feature_spec))
    extractor = FeatureExtractor(spec, fasta_path, fitted=True, wps_path=wps_path)
    try:
        extractor.extract_manifest(manifest_path, output_directory)
    finally:
        extractor.close()


def validate_cut_manifest(spec,manifest):
    if not spec.cut_encoder_path:return
    for row in manifest:
        if row['patient'] in spec.cut_training_patients:
            raise ValueError(f"{row['sample']}: donor overlaps cut encoder training; use independent encoder-training donors")
        if row['role'] in {'embryo_reference','mixed'} and row['stage'] not in spec.cut_training_stages:
            raise ValueError(f"{row['sample']}: stage was not represented in cut encoder training")


def encoded_bed_fragments(path,encoder,batch_size=4096):
    """Batch cut scoring, retaining every row for QC; invalid rows have code None."""
    def encode_chunk(records):
        codes=[];valid=[]
        for i,(fields,start,end) in enumerate(records):
            if encoder.spec.autosomes_only and not is_autosome(fields[0]):codes.append(None);continue
            try:codes.append(encoder._encode_base(fields[0],start,end,fields));valid.append(i)
            except IneligibleFragment:codes.append(None)
        if encoder.cut is not None and valid:
            cut=encoder.cut_codes([records[i] for i in valid]);stride=encoder.spec.cut_score_bins+1
            for i,c in zip(valid,cut):codes[i]=codes[i]*stride+int(c)
        for record,code in zip(records,codes):yield (*record,code)
    chunk=[]
    for record in bed_fragments(path):
        chunk.append(record)
        if len(chunk)>=batch_size:
            yield from encode_chunk(chunk);chunk=[]
    if chunk:yield from encode_chunk(chunk)
