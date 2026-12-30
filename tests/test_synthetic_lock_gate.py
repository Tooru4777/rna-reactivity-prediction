import copy
import json
from pathlib import Path
import shutil

import pytest

from src import synthetic_lock_gate as gate
from src import final_test_search_receipts as receipts
from src import cohort_selection_fixture as selection
from src import synthetic_test_clusters as clusters
from src.final_test_metadata import scan_metadata
from experiments.check_synthetic_lock_gate import generated_rows, write_source, write_lock, history_record
from tests.test_final_test_search_receipts import make_bundle, artifact


SOURCE = "a" * 64


def floor_inputs(assay_count=100, group_count=100):
    members = [receipts.sha256(f"fixture-{i}".encode()) for i in range(1000)]
    profiles = [{"source_sha256":SOURCE,"row_ordinal":i,"sequence_sha256":d,"sequence_id":f"rna-{i}","experiment_type":"2A3_MaP"} for i,d in enumerate(members)]
    profiles += [{"source_sha256":SOURCE,"row_ordinal":1000+i,"sequence_sha256":d,"sequence_id":f"rna-{i}","experiment_type":"DMS_MaP"} for i,d in enumerate(members[:assay_count])]
    groups = [members[i::group_count] for i in range(group_count)]
    assignments = {d:receipts.sha256("".join(x+"\n" for x in sorted(group)).encode()) for group in groups for d in group}
    return members,profiles,assignments


def floors(values): return gate.check_numeric_floors(*values,source_sha256=SOURCE)


def test_exact_numeric_boundaries_use_unique_rnas_and_accept_100_clusters():
    values=floor_inputs()
    values[1].append({**values[1][0],"row_ordinal":2000})
    result=floors(values)
    assert result["unique_rnas"]==1000 and result["profiles"]==1101
    assert result["unique_rnas_by_assay"]=={"2A3_MaP":1000,"DMS_MaP":100}
    assert result["clusters"]==100


@pytest.mark.parametrize("count",[999,1001])
def test_sample_count_is_exact_not_a_lower_bound(count):
    m,p,a=floor_inputs()
    m=m[:count] if count==999 else m+[receipts.sha256(b"extra")]
    with pytest.raises(gate.GateRejected,match="FLOOR_SAMPLE_SIZE"): floors((m,p,a))


@pytest.mark.parametrize("scarce_assay",["DMS_MaP","2A3_MaP"])
def test_many_profiles_do_not_replace_100_distinct_assay_rnas(scarce_assay):
    m,p,a=floor_inputs(assay_count=99)
    p += [{**p[-1],"row_ordinal":2000+i} for i in range(300)]
    if scarce_assay=="2A3_MaP":
        for profile in p:
            profile["experiment_type"]={"DMS_MaP":"2A3_MaP","2A3_MaP":"DMS_MaP"}[profile["experiment_type"]]
    with pytest.raises(gate.GateRejected,match="FLOOR_ASSAY_UNIQUE_RNAS"): floors((m,p,a))


def test_99_valid_canonical_clusters_fail_without_reallocation():
    with pytest.raises(gate.GateRejected,match="FLOOR_CLUSTER_COUNT"): floors(floor_inputs(group_count=99))


@pytest.mark.parametrize("change",["duplicate_member","duplicate_profile","missing_profile","wrong_source","unknown_assay","missing_cluster","bad_cluster_id"])
def test_structural_errors_cannot_be_hidden_by_scalar_counts(change):
    m,p,a=floor_inputs()
    if change=="duplicate_member":m[-1]=m[0]
    elif change=="duplicate_profile":p.append(dict(p[0]))
    elif change=="missing_profile":p=[x for x in p if x["sequence_sha256"]!=m[-1]]
    elif change=="wrong_source":p[0]["source_sha256"]="0"*64
    elif change=="unknown_assay":p[0]["experiment_type"]="unknown"
    elif change=="missing_cluster":a.pop(m[-1])
    elif change=="bad_cluster_id":a[m[0]]="f"*64
    with pytest.raises(gate.GateRejected):floors((m,p,a))


def fake_search(root,label,stage,roles):
    folder=root/label
    b,_,pin=make_bundle(folder,stage=stage,role_sequences=roles)
    if stage=="clustering":
        members=sorted(receipts.sha256(s.encode()) for s in roles["test"])
        pairs=[(d,d) for d in members]
        for i in range(0,1000,10): pairs += list(zip(members[i:i+9],members[i+1:i+10]))
        raw="".join(f"{q}\t{t}\t0.9\t1\t1\t120\t120\t120\n" for q,t in pairs).encode()
        search=b["searches"][0]
        search["hits"]=artifact(folder,search["hits"]["path"],raw);search["hit_count"]=len(pairs)
    path=folder/"receipt.json";path.write_bytes(receipts.json_bytes(b))
    return path,pin


@pytest.fixture(scope="module")
def base_lock(tmp_path_factory):
    root=tmp_path_factory.mktemp("synthetic-gate-base")
    repository=Path(__file__).parents[1]
    rows,dev=generated_rows();write_source(root/"source.csv",rows)
    raw=(root/"source.csv").read_bytes();source={"sha256":receipts.sha256(raw),"size_bytes":len(raw)}
    (root/"development.json").write_bytes(receipts.json_bytes({"scope":"synthetic_fixture_only","sequences":dev,"train":dev[:1],"cv":dev[1:]}))
    (root/"history.json").write_bytes(receipts.json_bytes(history_record(dev,receipts.sha256((root/"development.json").read_bytes()))))
    for name in ["final_test_protocol.md","research_freeze_2026-11-08.json"]:shutil.copy2(repository/"docs"/name,root/name)
    profiles,_=scan_metadata(root/"source.csv",expected_sha256=source["sha256"],expected_size_bytes=source["size_bytes"])
    exclusion,pin=fake_search(root,"exclusion","exclusion",{"candidates":sorted({p.sequence for p in profiles}),"development":dev})
    selected=selection.select_synthetic_profiles(root/"source.csv",expected_source=source,development_sequences=dev,exclusion_bundle=exclusion,expected_bundle_sha256=receipts.sha256(exclusion.read_bytes()),synthetic_take=1000,tool_pin=pin)
    (root/"selection.json").write_bytes(receipts.json_bytes(selected))
    lookup={receipts.sha256(p.sequence.encode()):p.sequence for p in profiles};seqs=[lookup[d] for d in selected["selected_sequence_digests"]]
    search,_=fake_search(root,"cluster-search","clustering",{"test":seqs})
    grouped=clusters.build_synthetic_clusters(seqs,clustering_bundle=search,expected_bundle_sha256=receipts.sha256(search.read_bytes()),tool_pin=pin)
    (root/"clusters.json").write_bytes(receipts.json_bytes(grouped))
    boundary,_=fake_search(root,"boundary","boundary",{"test":seqs,"development":dev,"train":dev[:1],"cv":dev[1:]})
    paths={"protocol":root/"final_test_protocol.md","freeze":root/"research_freeze_2026-11-08.json","source_csv":root/"source.csv","development":root/"development.json","history":root/"history.json","exclusion":exclusion,"selection":root/"selection.json","cluster_search":search,"clusters":root/"clusters.json","boundary":boundary}
    before={role:p.read_bytes() for role,p in paths.items()}
    created,_=write_lock(root,paths)
    assert created==root/"fixture.lock.json"
    assert all(p.read_bytes()==before[role] for role,p in paths.items())
    return root,pin


@pytest.fixture
def locked(base_lock,tmp_path):
    original,pin=base_lock;root=tmp_path/"case";shutil.copytree(original,root)
    path=root/"fixture.lock.json"
    return path,json.loads(path.read_bytes()),pin


def validate(path,lock,pin):
    path.write_bytes(receipts.json_bytes(lock))
    return gate.validate_synthetic_lock(path,expected_lock_sha256=receipts.sha256(path.read_bytes()),tool_pin=pin)


def update_role(path,lock,role,value):
    target=path.parent/lock["artifacts"][role]["path"];raw=receipts.json_bytes(value);target.write_bytes(raw)
    lock["artifacts"][role].update(sha256=receipts.sha256(raw),size_bytes=len(raw))
    for links in lock["dependencies"].values():
        if role in links:links[role]=receipts.sha256(raw)


def test_complete_fixture_replays_all_dependencies_but_never_grants_access(locked):
    path,lock,pin=locked;result=validate(path,lock,pin)
    assert result["synthetic_dependency_checks_passed"] is True
    assert result["numeric_floors"]["clusters"]==100
    assert result["boundary_directions_verified"]==8 and result["artifact_count"]==10
    for field in ["history_complete","eligible_final_manifest_created","production_access_gate_implemented","final_test_access_allowed","model_and_feature_dependencies_checked","target_schema_checked"]:assert result[field] is False
    with pytest.raises(gate.GateRejected,match="NO_FORMAL_ACCESS"):gate.require_formal_test_access(result)


def test_missing_lock_is_a_controlled_failure(locked):
    path,lock,pin=locked;path.unlink()
    with pytest.raises(gate.GateRejected,match="LOCK_MISSING_OR_UNREADABLE"):
        gate.validate_synthetic_lock(path,expected_lock_sha256="0"*64,tool_pin=pin)


def test_builder_never_overwrites_existing_lock(locked):
    path,lock,pin=locked
    before=path.read_bytes()
    paths={role:path.parent/record["path"] for role,record in lock["artifacts"].items()}
    with pytest.raises(ValueError,match="must not be overwritten"):write_lock(path.parent,paths)
    assert path.read_bytes()==before


@pytest.mark.parametrize("role",list(gate.DEPENDENCIES))
def test_any_missing_required_artifact_stops(locked,role):
    path,lock,pin=locked;(path.parent/lock["artifacts"][role]["path"]).unlink()
    with pytest.raises(gate.GateRejected,match="ARTIFACT_MISSING_OR_CHANGED"):validate(path,lock,pin)


@pytest.mark.parametrize("change",["null_sha","missing_role","missing_history_edge","stale_edge","cycle","changed_source","wrong_external_pin","formal_flag"])
def test_lock_and_dependency_mutations_fail_closed(locked,change):
    path,lock,pin=locked
    if change=="null_sha":lock["artifacts"]["source_csv"]["sha256"]=None
    elif change=="missing_role":lock["artifacts"].pop("clusters")
    elif change=="missing_history_edge":lock["dependencies"]["selection"].pop("history")
    elif change=="stale_edge":lock["dependencies"]["selection"]["source_csv"]="0"*64
    elif change=="cycle":lock["dependencies"]["history"]["history"]=lock["artifacts"]["history"]["sha256"]
    elif change=="changed_source":(path.parent/lock["artifacts"]["source_csv"]["path"]).write_bytes(b"changed")
    elif change=="formal_flag":lock["formal_access_authorized"]=True
    elif change=="wrong_external_pin":
        with pytest.raises(gate.GateRejected,match="LOCK_HASH_MISMATCH"):gate.validate_synthetic_lock(path,expected_lock_sha256="0"*64,tool_pin=pin)
        return
    with pytest.raises(gate.GateRejected):validate(path,lock,pin)


def test_incomplete_history_stops_before_metadata_parsing(locked,monkeypatch):
    path,lock,pin=locked;history=json.loads((path.parent/lock["artifacts"]["history"]["path"]).read_bytes())
    history["complete"]=False;history["unresolved"]=["old-run"]
    update_role(path,lock,"history",history)
    monkeypatch.setattr(selection,"scan_metadata",lambda *a,**k:pytest.fail("Must stop before metadata parsing"))
    with pytest.raises(gate.GateRejected,match="HISTORY_UNRESOLVED"):validate(path,lock,pin)


@pytest.mark.parametrize("role",["history","selection","clusters"])
def test_updated_artifact_hash_cannot_hide_semantic_changes(locked,role):
    path,lock,pin=locked;value=json.loads((path.parent/lock["artifacts"][role]["path"]).read_bytes())
    if role=="history":value["runs"][0]["sequence_digests"].pop()
    elif role=="selection":value["selected_profiles"].pop()
    else:value["assignments"].pop(next(iter(value["assignments"])))
    update_role(path,lock,role,value)
    with pytest.raises(gate.GateRejected):validate(path,lock,pin)


def test_inner_search_bytes_are_checked_not_just_outer_receipt_hash(locked):
    path,lock,pin=locked
    bundle_path=path.parent/lock["artifacts"]["boundary"]["path"];bundle=json.loads(bundle_path.read_bytes())
    (bundle_path.parent/bundle["searches"][0]["hits"]["path"]).write_bytes(b"corrupted")
    with pytest.raises(gate.GateRejected,match="BOUNDARY_REPLAY_FAILED"):validate(path,lock,pin)


@pytest.mark.parametrize("role,code",[("exclusion","SELECTION_REPLAY_FAILED"),("cluster_search","CLUSTER_REPLAY_FAILED"),("boundary","BOUNDARY_REPLAY_FAILED")])
@pytest.mark.parametrize("failure",["missing_direction","nonzero","timeout"])
def test_search_failures_propagate_through_each_gate_dependency(locked,role,code,failure):
    path,lock,pin=locked
    value=json.loads((path.parent/lock["artifacts"][role]["path"]).read_bytes())
    if failure=="missing_direction":value["searches"].pop()
    elif failure=="nonzero":value["searches"][0]["returncode"]=1
    else:value["searches"][0]["timed_out"]=True
    update_role(path,lock,role,value)
    with pytest.raises(gate.GateRejected,match=code):validate(path,lock,pin)


def test_oom_log_is_not_overridden_by_zero_exit_status(locked):
    path,lock,pin=locked;role="exclusion"
    bundle_path=path.parent/lock["artifacts"][role]["path"]
    value=json.loads(bundle_path.read_bytes())
    record=value["searches"][0]["stderr"]
    raw=b"Out of memory\n";(bundle_path.parent/record["path"]).write_bytes(raw)
    record.update(sha256=receipts.sha256(raw),size_bytes=len(raw))
    update_role(path,lock,role,value)
    with pytest.raises(gate.GateRejected,match="SELECTION_REPLAY_FAILED"):validate(path,lock,pin)


def test_boundary_hit_is_never_accepted_as_a_passing_dependency(locked):
    path,lock,pin=locked;role="boundary"
    bundle_path=path.parent/lock["artifacts"][role]["path"];value=json.loads(bundle_path.read_bytes())
    first=value["searches"][0]
    selected=json.loads((path.parent/lock["artifacts"]["selection"]["path"]).read_bytes())
    dev=json.loads((path.parent/lock["artifacts"]["development"]["path"]).read_bytes())
    q=selected["selected_sequence_digests"][0];t=receipts.sha256(dev["sequences"][0].encode())
    raw=f"{q}\t{t}\t0.9\t1\t1\t120\t120\t120\n".encode()
    record=first["hits"];(bundle_path.parent/record["path"]).write_bytes(raw)
    record.update(sha256=receipts.sha256(raw),size_bytes=len(raw));first["hit_count"]=1
    update_role(path,lock,role,value)
    with pytest.raises(gate.GateRejected,match="BOUNDARY_REPLAY_FAILED"):validate(path,lock,pin)


def test_new_source_hash_cannot_reuse_stale_selected_profile_keys(locked):
    path,lock,pin=locked;role="source_csv"
    source=path.parent/lock["artifacts"][role]["path"]
    raw=source.read_bytes().replace(b"must-not-parse",b"different-text")
    source.write_bytes(raw);record=lock["artifacts"][role]
    record.update(sha256=receipts.sha256(raw),size_bytes=len(raw))
    for links in lock["dependencies"].values():
        if role in links:links[role]=record["sha256"]
    with pytest.raises(gate.GateRejected,match="SELECTION_CHANGED"):validate(path,lock,pin)


def test_frozen_thresholds_and_required_ancestry_are_not_runtime_options():
    frozen=json.loads((Path(__file__).parents[1]/"docs/research_freeze_2026-11-08.json").read_text(encoding="utf-8"))
    design=frozen["cohort_design"]
    assert (gate.FORMAL_RNAS,gate.MIN_ASSAY_RNAS,gate.MIN_CLUSTERS)==(design["unique_sequences"],design["min_unique_sequences_per_assay"],design["min_test_similarity_clusters"])
    assert {"source_csv","development","history","exclusion","freeze"}==set(gate.DEPENDENCIES["selection"])
    assert {"selection","cluster_search"}==set(gate.DEPENDENCIES["clusters"])
