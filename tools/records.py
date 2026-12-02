"""Reconcile recorded replies, token accounting, inputs, and continuation prefixes."""
from collections import Counter
import csv
from functools import lru_cache
import io
import json
import re
from zipfile import ZipFile

from evidence import CASE, ROOT, csv_rows, digest, read, relative, require, save_json

def reply_identity(r):
    usage=r["usage"]
    return (r["agent_id"],r["prompt_sha256"],r["content"],usage["prompt_tokens"],usage["completion_tokens"])

def run(e):
    index=csv_rows(ROOT/"metadata/runs.csv")
    members=e.rows
    runs_by_path={r["manifest"]:r for r in index}
    historical={(r["archive"],r["source_file"]):r for r in csv_rows(ROOT/"metadata/historical_source.csv")}
    sources=[ROOT/"study/table5_320_candidate01/source",ROOT/"study/table5_320_candidate01/section54_adaptation/scheduled_source",
             ROOT/"study/dualfuxian/dualsystem-实验"]
    @lru_cache(maxsize=None)
    def hash_if_present(p):
        return digest(p) if p.is_file() else None
    def archived_replies(path,archive):
        member=path.rpartition("/")[0]+"/api_replies.jsonl"
        with ZipFile(ROOT/"raw"/archive) as z:
            return [json.loads(line) for line in z.open(member) if line.strip()]
    results=[]
    statuses=Counter()
    prefix_count=prefix_replies=total_replies=local_calls=remote_calls=0
    fingerprints=set()
    for entry in sorted(index,key=lambda row:row["manifest"]):
        name=entry["manifest"];archive=entry["archive"]
        require(members[name]["archive"]==archive and members[name]["sha256"]==entry["manifest_sha256"],"Manifest index mismatch: "+name)
        m=read(e.path(name));status=m["status"];statuses[status]+=1
        require(status==entry["status"],"Completion status differs: "+name)
        source=m.get("source_sha256",{})
        gaps=[]
        for key,sha in source.items():
            key=key.replace("\\","/")
            variant=historical.get((archive,key))
            locs=[s/key for s in sources]
            if variant and variant["study_path"]:locs.append(ROOT/"study"/relative(variant["study_path"]))
            if not any(hash_if_present(p)==sha for p in locs):
                require(variant and not variant["study_path"] and variant["sha256"]==sha,
                        f"Missing unlisted source revision: {archive}/{key}")
                gaps.append(key)
        for inp in m.get("inputs",{}).values():
            file=ROOT/"study"/e.inputs[inp["path"],inp["sha256"]]
            require(hash_if_present(file)==inp["sha256"],"Input hash differs: "+name)
            fingerprints.add(inp["sha256"])
        item=dict(archive=archive,manifest=name,status=status,source_files=len(source),unrecovered_sources=gaps)
        results.append(item)
        if status!="completed":continue
        require(m["completed_steps"]==m["expected_steps"] and m["completed_steps"]>0,"Incomplete workday: "+name)
        records=archived_replies(name,archive)
        require(all(re.fullmatch("[0-9a-f]{64}",r["prompt_sha256"]) for r in records),"Invalid prompt digest")
        counted=Counter((r["agent_id"],r["usage"]["prompt_tokens"],r["usage"]["completion_tokens"],
                         r["content"].replace("\n"," ").replace("\r"," ")[:500]) for r in records)
        prefix=name.rpartition("/")[0]+"/"
        with ZipFile(ROOT/"raw"/archive) as z, z.open(prefix+"llm_usage.csv") as raw:
            ledger=Counter((r["Agent_ID"],int(r["Prompt_Tokens"]),int(r["Completion_Tokens"]),r["Raw_JSON"])
                           for r in csv.DictReader(io.TextIOWrapper(raw,encoding="utf-8-sig",newline="")))
        require(ledger==counted,"Reply content or token ledger differs: "+name)
        reused=m["reused_replies"]
        require(len(records)==m["recorded_replies"]==reused+m["new_local_calls"]+m["new_remote_calls"],
                "Call accounting differs: "+name)
        item.update(steps=m["completed_steps"],replies=len(records),reused=reused,local=m["new_local_calls"],remote=m["new_remote_calls"])
        if m.get("replay_source"):
            parent=relative(m["replay_source"])+"/run_manifest.json"
            original=archived_replies(parent,runs_by_path[parent]["archive"])
            # A shared first day deliberately uses only the initial portion of its parent.
            require(len(original)>=reused and all(reply_identity(a)==reply_identity(b) for a,b in zip(records[:reused],original[:reused],strict=True)),
                    "Continuation prefix differs: "+name)
            prefix_count+=1;prefix_replies+=reused;item["parent_manifest"]=parent
        else:
            require(reused==0,"Reused replies have no parent: "+name)
        total_replies+=len(records);local_calls+=m["new_local_calls"];remote_calls+=m["new_remote_calls"]
    protocols={}
    for path in sorted((ROOT/"study"/CASE).glob("table7*/**/protocol.json")):
        references=read(path)["archive_sha256"]
        for source,sha in references.items():
            require(hash_if_present(e.path(source))==sha, f"Protocol reference differs: {source}")
        protocols[path.relative_to(ROOT).as_posix()]=len(references)
    summary=dict(status_counts=dict(statuses),unique_input_hashes=len(fingerprints),recorded_reply_rows=total_replies,
                 reported_new_local_calls=local_calls,reported_new_remote_calls=remote_calls,linked_runs=prefix_count,
                 ordered_prefix_replies=prefix_replies,runs_with_incomplete_source=sum(bool(r["unrecovered_sources"]) for r in results),
                 verified_protocol_references=sum(protocols.values()))
    save_json(e.work/"results/records.json",dict(summary=summary,runs=results,ablation_protocols=protocols))
    print(f"Verified {total_replies:,} recorded reply rows in {statuses['completed']} completed manifests and {prefix_count} ordered continuation links.")
