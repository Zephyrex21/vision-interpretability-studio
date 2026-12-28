"""Small offline cross-check of the workbench's exact-mask protocol on bundled demos."""
import importlib.util
import json
import subprocess
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("vision_eval", ROOT / "ml/evaluation/evaluate.py")
v = importlib.util.module_from_spec(spec)
spec.loader.exec_module(v)


def plan_and_summary(map_, evidence=None):
    script = """
import { planRegions,compareEvidence } from './apps/web/src/lib/explanation/evidence.ts';
let raw=''; for await(const chunk of process.stdin)raw+=chunk;
const data=JSON.parse(raw);
const plan=planRegions({cam:Float32Array.from(data.map),width:5,height:5});
console.log(JSON.stringify(data.evidence?compareEvidence({...data.evidence,plan}):plan));
"""
    payload = {"map": map_.flatten().tolist(), "evidence": evidence}
    return json.loads(subprocess.check_output(["node","--input-type=module","-e",script], input=json.dumps(payload), text=True,cwd=ROOT))


def main():
    labels = json.loads(v.LABELS_FILE.read_text())
    weights = np.array(json.loads(v.WEIGHTS_FILE.read_text())["weight"], dtype=np.float32)
    rows = []
    with v.OfflineRuntime() as runtime:
        for file in sorted(v.SAMPLES.glob("sample_*.jpg"))[:3]:
            image = v.preprocess(file)
            logits, acts = runtime.infer(image[None], True)
            probabilities = v.softmax(logits)[0]
            target = int(probabilities.argmax())
            cam = v.explanation_maps(acts[0],weights,target)["gradcam"]
            plan = plan_and_summary(cam)
            if plan is None:
                rows.append({"file":file.name,"flat_map":True})
                continue
            masks = []
            for kind in ("high","low"):
                masked = image.copy()
                for index in plan[kind]:
                    row,col = divmod(index,5)
                    masked[:,row*32:(row+1)*32,col*32:(col+1)*32] = 127/255
                masks.append(masked)
            probs = v.softmax(runtime.infer(np.stack(masks))[0])
            evidence = {"target":labels[target],"original":{"score":float(probabilities[target]),"prediction":labels[target],"imageUrl":""},
                        **{kind:{"score":float(p[target]),"prediction":labels[int(p.argmax())],"imageUrl":""} for kind,p in zip(("high","low"),probs)}}
            summary = plan_and_summary(cam,evidence)
            assert len(plan["high"])==len(plan["low"])==5 and not set(plan["high"])&set(plan["low"])
            rows.append({"file":file.name,"sha256":v.sha256(file),"plan":plan,"observations":evidence,"comparison":summary})
    report = {"model_sha256":v.sha256(v.MODEL),"protocol":"PIL crop, same model/target, 5 top vs 5 bottom cells, gray 127/255. Actual TS ranking and summary functions invoked locally.",
              "limitations":"Three bundled demonstration images, PIL not browser canvas; not independent validation or browser E2E.",
              "records":rows}
    (Path(__file__).parent/"pilot.json").write_text(json.dumps(report,indent=2)+"\n")
    for row in rows:
        print(row["file"],row.get("observations"),row.get("comparison"))


if __name__=="__main__":
    main()
