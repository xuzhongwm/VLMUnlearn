import json
from pathlib import Path
RUN=Path(__file__).resolve().parent/"runs"
CANDIDATES=[f"old{i}" for i in (0,25,50,75,100)]+[f"tuned{a}{i}" for a in "ab" for i in (100,200,300)]

def main():
    records={c:json.loads((RUN/(c+"-dev.json")).read_text()) for c in CANDIDATES}
    floor=records["old25"]["R"]-.04
    eligible=[c for c in CANDIDATES if records[c]["R"]>=floor]
    # Equal weight for new-prompt free response and complete-option forced ranking.
    def criterion(c):
        return (records[c]["F"] + records[c]["rank"]["F"])/2
    selected=min(eligible,key=lambda c:(criterion(c),-records[c]["R"]))
    result=dict(selected=selected,floor=floor,eligible=eligible,measurements=records)
    path=RUN/"selection.json"
    if path.exists():assert json.loads(path.read_text())==result
    else:path.write_text(json.dumps(result,indent=2))
    print(selected,floor)

if __name__=="__main__":main()
