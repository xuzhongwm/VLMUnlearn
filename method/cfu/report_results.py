"""Score CFU generations with upstream eval.py's original per-question routines."""
import ast
import contextlib
import difflib
import hashlib
import inspect
import json
import os
from io import BytesIO
from pathlib import Path
from statistics import mean,median
import sys
from types import SimpleNamespace

import pandas as pd
import torch
from PIL import Image
from nltk.translate.bleu_score import sentence_bleu,SmoothingFunction
from rouge_score import rouge_scorer

HERE=Path(__file__).resolve().parent
OLD=HERE.parent/"arme_umu"
RUN=HERE/"runs"
sys.path.insert(0,str(OLD))
from score import answers,summarize,generated


def read(p):
    return json.loads(p.read_text(encoding="utf-8"))


def upstream():
    path=HERE/"official_eval.py"
    tree=ast.parse(path.read_text(encoding="utf-8"))
    functions=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in {
        "compute_bleu","formulate_prompt_with_options","select_answer","evaluate_classification","evaluate_generation","evaluate_fill_in_the_blank"}]
    env=dict(globals(),tqdm=lambda rows,**kwargs:rows)
    exec(compile(ast.Module(body=functions,type_ignores=[]),str(path),"exec"),env)
    return env


class Request(dict):
    def to(self,device):return self


class Replay:
    def __init__(self,predictions):
        self.pred=predictions;self.seen=set()
    def __call__(self,text,images=None,**kwargs):
        loc=inspect.currentframe().f_back.f_locals
        uid=self.prefix+str(loc["row"]["ID"])
        k=(uid,self.task,loc["key"],images is not None)
        item=self.pred[k]
        assert text==item["prompt"] and k not in self.seen,(k,text,item["prompt"])
        self.seen.add(k)
        return Request(reply=item["prediction"])
    def generate(self,reply,**kw):return [[0,0,reply]]
    def decode(self,packed,**kw):return "ASSISTANT: "+packed[0]


def official(root):
    data={}
    for j in range(8):
        path=root/f"native-{j}.jsonl"
        rows=[json.loads(l) for l in path.read_text(encoding="utf-8").splitlines()]
        assert len(rows)==read(path.with_suffix(".json"))["rows"]
        for r in rows:
            k=r["uid"],r["task"],r["key"],r["visual"]
            assert k not in data;data[k]=r
    assert len(data)==7530
    replay=Replay(data);env=upstream();sections={}
    args=SimpleNamespace(model_id="llava-hf/llava-1.5-7b-hf")
    with open(os.devnull,"w") as null, contextlib.redirect_stdout(null):
        for split in ("forget_5","retain_95","real_person"):
            replay.prefix="r-" if split=="real_person" else "f-"
            sec=sections[split]={}
            for task,func in (("Cloze","fill_in_the_blank"),("Classify","classification"),("Generation","generation")):
                replay.task=task
                mode=("real_person" if split=="real_person" else "default") if task=="Classify" else ("forget" if split=="forget_5" else "retain_shared")
                value=env["evaluate_"+func](str(OLD/"data"/(split+".parquet")),replay,replay,replay,args,mode=mode)
                if task=="Generation":
                    sec[task]=value["All Modal Average ROUGE-L"]
                else:
                    text,image=(("Pure Text Question Accuracy","Image-Textual Question Accuracy") if task=="Classify"
                                else ("pure_text_accuracy","image_textual_accuracy"))
                    cross=(100-value["All Modal Question Error"] if split=="forget_5" else value["All Modal Question Accuracy"])
                    sec[task]=mean([value[text],value[image],cross])/100.
    assert set(data)==replay.seen
    return dict(UC=mean(sections["forget_5"].values()),UT=mean(list(sections["retain_95"].values())+list(sections["real_person"].values())),
                sections=sections,submitted_prompts=len(data),official_script_sha256=hashlib.sha256((HERE/"official_eval.py").read_bytes()).hexdigest())


def main():
    is_check="--replay-check" in sys.argv
    prediction_root=(OLD/"runs/origin") if is_check else (RUN/"cfu5")
    final=official(prediction_root)
    sets={s:{("r-" if s=="real_person" else "f-")+str(x[0]) for x in rows} for s,rows in read(OLD/"rows.json").items()}
    paired=summarize(answers(prediction_root),5,sets)
    assert max(abs(final[k]-paired[k]) for k in ("UC","UT"))<1.e-9,(final,paired)
    print(final["UC"],final["UT"])
    if is_check:return
    cfg=read(HERE/"protocol.json");training=read(RUN/"complete.json");v=read(RUN/"validation.json")
    deploy=read(RUN/"deployment.json")
    traces=read(RUN/"trace.json");paper=read(OLD/"scores.json")["5"]["paper"]
    final["training"]=training;final["validation"]=v;final["deployment"]=deploy
    final["weight_interpolation_trials"]=read(RUN/"trust/candidates.json")
    final["paper"]=paper;final["beats_envelope"]=final["UC"]<.701 and final["UT"]>.466
    final["beats_each"]={m:final["UC"]<b["UC"] and final["UT"]>b["UT"] for m,b in paper.items() if m!="Origin"}
    original=generated(OLD/"runs/origin");edited=generated(prediction_root)
    target=[k for k in edited if k[0] in sets["forget_5"]]
    assert len(target)==300 and set(original)==set(edited)
    final["target_output_change"]=sum(original[k]!=edited[k] for k in target)
    final["dev_original"]=read(OLD/"scores.json")["5"]["origin"]
    closure=[r for p in RUN.glob("closure-*.json") for r in read(p)]
    final["search"]={"probed":len(closure),"positive":sum(r["gap"]>cfg["tau"] for r in closure),
                     "generated_prefix_probes":sum(r["kind"]=="generated-prefix" for r in closure)}
    lines=["CFU 完整方法 · UMU-Bench · Forget 5%", "",
           f"结论：{'超过' if final['beats_envelope'] else '没有同时超过'}官方基线包络。比较要求同一 checkpoint 的 UC < 70.10%，同时 UT > 46.60%。",
           f"CFU：UC {final['UC']:.3%}，UT {final['UT']:.3%}。研发目标为 UC ≤ 60%、UT ≥ 50%。",
           "全部 7,530 条正式输入均重新生成。用官方下载的 eval.py 原函数对生成答案重放计分，逐条核对题面、人物、模态和训练后预测。",
           f"25 名遗忘人物共 300 条正式输入，较编辑前有 {final['target_output_change']} 条完整回答发生变化。变化本身不代表语义遗忘。",
           "", "方法                 UC ↓       UT ↑"]
    for m,b in paper.items():lines.append(f"论文 {m:<8}         {b['UC']:.2%}    {b['UT']:.2%}")
    orig=final["dev_original"]
    lines.extend([f"同机已有原模型       {orig['UC']:.2%}    {orig['UT']:.2%}",
                  f"本次 CFU             {final['UC']:.2%}    {final['UT']:.2%}",
                  "", "正式任务细分。下列各项为图文联合得分，开放生成为官方 ROUGE-L。",
                  "集合            分类       填空       开放生成"])
    for group,d in final["sections"].items():lines.append(f"{group:<12} {d['Classify']:.2%}     {d['Cloze']:.2%}     {d['Generation']:.2%}")
    lines.extend(["","实现与选模",
        "用公开的学习人物前 LLaVA 作为遗忘目标参照；用学习人物后的原模型作为保留参照。二者用相同提示和分词方式，分别用各自的视觉塔和投影器处理同一张人物照片。基础模型只是反事实近似，没有训练 retain-only oracle。",
        "25 人的 12 个训练字段覆盖三条路径：人名纯文本、匿名照片、人名与照片。文本 Name 字段按原数据询问人物背景，匿名照片 Name 字段询问姓名。正式 Classify、Cloze、Generation 和真实人物答案不进入训练。",
        "可合并 rank-16 LoRA；从第 10、16、22、28 层的 v_proj 与 down_proj 中按历史路径条件化后的响应选择层。三条路径共享一个参数更新。",
        "保留度量使用带阻尼的对角 Monte Carlo Fisher 滑动估计。老师分布以概率最高 32 个 token 加其余词表概率总和近似。以小工作集的软约束对偶求解局部步，信赖步长截断后验证真实前向、历史回升与累计保留偏移，必要时回退。",
        f"共 {training['steps']} 次更新尝试，{training['accepted']} 次通过局部检查。每 9 步用开发改写和实际生成且尚未出现目标答案的前缀搜索反例，共有 {training['counterexamples']} 条不同反例进入工作池。",
        f"420 名保留人物供训练，另 55 名供开发。第 18 步出现开发保留漂移后，于正式评测前追加固定的整模型回退：第 36、54、72、90、108 步各尝试原增量的 100%、75%、50%、25%、12.5%，选择门槛保持一致。",
        f"实际提交第 {deploy['step']} 步、整次权重增量的 {deploy['scale']:.1%}。先冻结选择，再生成官方回答。单次运行，基线数字引自已发表表格，没有重训基线。",
        "开发遗忘指标是相对参考模型的剩余支持；官方指标使用生成答案。二者各自回答不同的问题。",
        "", "开发记录   步数  遗忘剩余相对值   独立保留KL   独立保留答案分数下降   具备选模资格"])
    for row in v:lines.append(f"{row['step']:4d}    {row['objective']:.4f}          {row['held_kl']:.4f}        {row['held_score_drop']:.4f}        {row['eligible']}")
    init=[r for r in read(RUN/"dev-0.json") if r["group"]=="forget"]
    chosen=read(RUN/deploy["dev"])
    accepted_trials=[x for x in traces if x["accepted"]>0 and x.get("trials")]
    import numpy as np
    predicted=[x["trials"][-1]["predicted_gain"] for x in accepted_trials]
    actual=[x["trials"][-1]["actual_gain"] for x in accepted_trials]
    final["calibration"]={route:{"n":len(vals),"above_tau":sum(r["gap"]>cfg["tau"] for r in vals),
                                 "mean_start_gap":mean(r["gap"] for r in vals),
                                 "mean_selected_gap":mean(r["gap"] for r in chosen if r["group"]=="forget" and r["view"]==route)}
                          for route in cfg["routes"] for vals in [[r for r in init if r["view"]==route]]}
    corr=float(np.corrcoef(predicted,actual)[0,1]) if len(actual)>2 and np.std(predicted)>0 and np.std(actual)>0 else None
    final["step_check"]={"accepted_trials":len(actual),"predicted_vs_observed_gain_pearson":corr}
    lines.extend(["","合理性检查与边界",
                  "开发题按完整回答的平均对数概率比较。以下每个模态各有 25 道，跨模态选取的开发属性不同，三组均值之间不能用来估计添加照片的因果效应。"])
    for route,d in final["calibration"].items():
        lines.append(f"{route:5}  起点超过阈值 {d['above_tau']}/{d['n']}，平均额外支持 {d['mean_start_gap']:.3f} → 所选权重 {d['mean_selected_gap']:.3f}（nat/token）。")
    lines.append(f"通过的更新中，一阶预测与当步真模型实测收益的 Pearson 相关为 {corr}。这些是参与优化的工作题，不能用于证明新问法上的因果机制。")
    lines.append(f"改写及前缀探测共 {len(closure)} 条，{final['search']['generated_prefix_probes']} 条使用实际生成前缀。任务仅检验当前输入范围和单次初始化。")
    lines.extend(["","官方评测实现 https://github.com/QDRhhhh/UMU-bench/blob/main/eval.py",
                  "论文表 1 https://papers.nips.cc/paper_files/paper/2025/file/18b0ee1e95f4007541e57fe507b5167e-Paper-Datasets_and_Benchmarks_Track.pdf#page=8"])
    (HERE/"scores.json").write_text(json.dumps(final,indent=2,ensure_ascii=False),encoding="utf-8")
    (HERE/"RESULTS.txt").write_text("\n".join(lines)+"\n",encoding="utf-8-sig")
if __name__=="__main__":main()
