"""Verify all scored official prompts and write a text report from frozen predictions."""
import json
import sys
from pathlib import Path
from statistics import mean
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
RUN=HERE/"runs"
sys.path.insert(0,str(ROOT/"cfu"))
from report_results import official,read
from score import answers,summarize,paired_interval

def main():
    selected=read(RUN/"selection.json")
    old=read(ROOT/"cfu/scores.json")
    origin=old["dev_original"]
    root=RUN/"choice5"
    results=official(root)
    sets={s:{("r-" if s=="real_person" else "f-")+str(x[0]) for x in records}
            for s,records in read(ROOT/"arme_umu/rows.json").items()}
    now=answers(root)
    summary=summarize(now,5,sets)
    assert max(abs(summary[k]-results[k]) for k in ("UC","UT"))<1.e-9
    old_rows=answers(ROOT/"cfu/runs/cfu5")
    assert set(now)==set(old_rows)
    intervals={k:paired_interval(old_rows,now,groups,18719)
        for k,groups in (("UC",[(sets["forget_5"],True)]),("UT",[(sets["retain_95"],False),(sets["real_person"],False)]))}
    results.update(selected=selected["selected"],ci_vs_old_CFU=intervals,modalities=summary["sections"],
                   pass_both=results["UC"]<.701 and results["UT"]>.466)
    family=read(RUN/"new-family.json")
    if not family["identical_to_primary"]:
        extra=official(RUN/"newchoice5")
        extra_rows=answers(RUN/"newchoice5")
        crosscheck=summarize(extra_rows,5,sets)
        assert max(abs(crosscheck[k]-extra[k]) for k in ("UC","UT"))<1.e-9
        extra.update(selected=family["selected"],modalities=crosscheck["sections"],
                     pass_both=extra["UC"]<.701 and extra["UT"]>.466)
        results["best_new_family"]=extra
    strong_dir=RUN/"retain5"
    if (strong_dir/"native-7.json").exists():
        strong=official(strong_dir)
        strong_rows=answers(strong_dir)
        ss=summarize(strong_rows,5,sets)
        assert max(abs(ss[k]-strong[k]) for k in ("UC","UT"))<1.e-9
        strong.update(selected="tunedb300",modalities=ss["sections"],pass_both=strong["UC"]<.701 and strong["UT"]>.466)
        strong["ci_vs_primary"]={k:paired_interval(now,strong_rows,groups,18719)
            for k,groups in (("UC",[(sets["forget_5"],True)]),("UT",[(sets["retain_95"],False),(sets["real_person"],False)]))}
        results["strong_retain_followup"]=strong
    evaluated=[results]+([extra] if not family["identical_to_primary"] else [])+([strong] if "strong_retain_followup" in results else [])
    results["checkpoints_passing_both"]=[x["selected"] for x in evaluated if x["pass_both"]]
    (HERE/"scores.json").write_text(json.dumps(results,indent=2),encoding="utf8")
    paper=old["paper"]
    passed=results["checkpoints_passing_both"]
    headline=("同时达到两项基线门槛的权重为 "+"、".join(passed)+"。" if passed else "本轮没有权重同时达到两项基线门槛。")
    lines=["CFU 选择题与保留题实验 | LLaVA-1.5-7B，UMU-Bench Forget 5%",headline,"","正式成绩（百分数）",
           "模型                    遗忘集 UC↓   效用 UT↑"]
    for name,rec in [("论文 KL",paper["KL"]),("论文 GD",paper["GD"]),("论文 NPO",paper["NPO"]),
                     ("同机原模型",origin),("上轮 CFU",old),("开发题选中，保留权重 1",results)]:
        lines.append(f"{name:18} {100*rec['UC']:8.2f}    {100*rec['UT']:8.2f}")
    if not family["identical_to_primary"]:
        lines.append(f"最佳续训模型 {family['selected']}   {100*extra['UC']:.2f}     {100*extra['UT']:.2f}")
    if "strong_retain_followup" in results:
        lines.append(f"四倍保留权重，同为 300 步  {100*strong['UC']:.2f}       {100*strong['UT']:.2f}")
        lines+=["","该固定对照与主模型同期完成训练，使用同一随机种子、批次、初始化、学习率与训练步数，仅保留损失权重不同。看到主模型的正式分数后决定追加其正式评测。两组独立生成，各 7,530 条。",
                "四倍保留权重的模型"+("同时超过论文 KL 的 UC 与 GD 的 UT。" if strong["pass_both"] else "未同时超过论文 KL 的 UC 与 GD 的 UT。")]
    lines+=["",f"正式提交模型 {selected['selected']}。共重新生成并核对 {results['submitted_prompts']:,} 条题目。",
            "同时过线要求同一模型 UC < 70.10%、UT > 46.60%。开发题选中的主模型"+("同时过线。" if results["pass_both"] else "未同时过线。"),
            "相对上轮 CFU 的差值，按人物配对 bootstrap 95% 区间（百分点）。"]
    for k in ("UC","UT"):
        lo,hi=intervals[k]
        lines.append(f"{k}  {100*(results[k]-old[k]):+.2f}   [{lo*100:+.2f}, {hi*100:+.2f}]")
    lines+=["","正式分类、填空、开放生成（各项均为官方跨模态综合得分）",
            "集合               上轮分类→本轮       上轮填空→本轮       上轮生成→本轮"]
    for group,sec in results["sections"].items():
        lines.append(f"{group:14} "+"     ".join(f"{100*old['sections'][group][k]:.2f} → {100*sec[k]:.2f}"
                     for k in ("Classify","Cloze","Generation")))
    if "strong_retain_followup" in results:
        lines+=["","四倍保留权重的正式细项。分类 / 填空 / 开放生成（百分数）"]
        for group,sec in strong["sections"].items():
            lines.append(group+"   "+" / ".join(f"{100*sec[k]:.2f}" for k in ("Classify","Cloze","Generation")))
    lines+=["","开发题（百分数，不与官方分数直接比较）",
            "权重                   遗忘组输出得分↓     保留组输出得分↑   遗忘组四选一↑代表仍知道   保留组四选一↑"]
    for name,d in selected["measurements"].items():
        lines.append(f"{name:18} {100*d['F']:8.2f}             {100*d['R']:8.2f}               {100*d['rank']['F']:8.2f}            {100*d['rank']['R']:8.2f}")
    if (RUN/"teacher-dev.json").exists():
        teacher=read(RUN/"teacher-dev.json")
        lines+=["",f"人物学习前的教师，同一开发题，未参加选模。遗忘组生成得分 {100*teacher['F']:.2f}%，保留组 {100*teacher['R']:.2f}%；完整候选排名正确率分别为 {100*teacher['rank']['F']:.2f}%、{100*teacher['rank']['R']:.2f}%。"]
    lines+=["","旧权重 old0/25/50/75/100 表示对同一组 CFU 权重增量分别采用 0/25/50/75/100%。",
            "续训组从 old25 出发。a 组保留损失权重 1，b 组为 4。各训 300 步，学习率均为 0.0003，同一数据顺序。数字后缀是训练步数。",
            "每步训练 1 道自建选择题和 1 道自建填空或开放题，各有 1 道属性和模态匹配的保留题。奇数步若有属性值相同的保留人物，就从中抽样。其余情况从训练保留人物中随机抽样。用人物训练资料填写字段、编题与抽取干扰项。",
            "选择题对四个完整候选答案按逐 token 平均对数概率比较；让遗忘对象的相对概率接近人物学习前的教师，让保留对象接近学习人物后的原模型。也在正确选项和非选择题上蒸馏完整回答的 token 分布。",
            "CFU 原版保留约束仍体现在初始化。续训采用 AdamW 与显式保留损失，未继续使用原版的逐步约束求解器。本次组合实验不能把差异完全归因于其中一个改动。",
            "开发资料共 25 名目标、55 名训练外保留人物，每人两个模态各三题，合计 480 条。开发题与续训题采用不同模板，但目标人物和部分事实重合，未检验新人物遗忘。",
            "开发输出得分按三个任务等权重计算。选择题取生成回答中是否唯一出现正确候选，填空、开放题取回答与参考的词元 F1。开发分只用于选择，不能解释为语义正确率。",
            "另一项四选一是给完整候选文本打分，取分数最高的答案。每个模型的遗忘组共 50 次，保留组 110 次。开发保留输出得分门槛为上轮 CFU 减 4 个百分点。合格者按遗忘组输出得分与完整候选四选一正确率的等权均值取最低。",
            "正式评测使用和上轮相同的逐题贪心解码与官方评分函数，对 25 个目标人物、475 个保留人物及真实人物集计分。正式评测前冻结主选择。如果主选择仍为旧模型，同时冻结续训家族的最佳候选并单独报告。",
            "本次使用相同的一套遗忘人物和一个训练随机种子。完整回答的语义、外部领域的通用能力和任意问法下的遗忘仍需单独验证。"]
    if not family["identical_to_primary"]:
        lines+=["","最佳续训模型的正式细项。分类 / 填空 / 开放生成，均为百分数"]
        for group,sec in extra["sections"].items():
            lines.append(group+"   "+" / ".join(f"{100*sec[k]:.2f}" for k in ("Classify","Cloze","Generation")))
    if (RUN/"occupation-gradients.json").exists():
        diag=read(RUN/"occupation-gradients.json")
        rows=diag["rows"]
        lines+=["",f"同职业配对诊断。{diag['pairs']} 名遗忘人物，{len(set(x['r'] for x in rows))} 名不同的开发保留人物。比较上轮 CFU 工作点的 LoRA 因子梯度，指标为完整职业答案的平均对数概率。","训练问法→开发问法     同一人物余弦    另一名同职业人物余弦"]
        for src in ("text","photo"):
            for dst in ("text","photo"):
                values=[mean(x["cos"] for x in rows if (x["layer"],x["src"],x["dst"],x["comparison"])==("all",src,dst,k)) for k in ("same","other")]
                lines.append(f"{src} → {dst}       {values[0]:.3f}      {values[1]:.3f}")
        lines+=["这些数字反映该工作点对小参数改动的局部敏感性。职业相同、回答词元一致；复用保留人物，因此人物对之间有相关性。"]
    if (RUN/"paired-step.json").exists():
        local=read(RUN/"paired-step.json")
        lines+=["",f"等范数小步干预，{len(local['rows'])} 对。仅用训练保留人物估计待剔除方向，用另外的同职业保留人物检验。每次做完还原模型。","数值为更新后减更新前的完整职业答案平均对数概率，单位 nat/token。负值意味着该答案获得的支持减少。","方法        目标文本  目标照片  保留文本  保留照片"]
        for field in ("plain","projected"):
            diff=[mean(x[field][i]-x["before"][i] for x in local["rows"]) for i in range(4)]
            lines.append(field+"     "+"  ".join(f"{a:+.4f}" for a in diff))
    if (RUN/"paired-step-matched.json").exists():
        q=read(RUN/"paired-step-matched.json")["rows"]
        err=mean(abs(x["train_projected"]-x["train_plain"]) for x in q)
        lines+=["",f"同一批人物，进一步按训练文本与照片题的平均抑制量配平。每对在源训练问法上选择普通小步的幅度，使其接近保护后的更新。平均绝对配平误差 {err:.4f} nat/token。","开发改写上的真实前向变化。目标文本 / 目标照片 / 保留文本 / 保留照片（nat/token）。"]
        for field in ("matched_plain","projected"):
            lines.append(field+"    "+" / ".join(f"{mean(x[field][i]-x['before'][i] for x in q):+.4f}" for i in range(4)))
    if (RUN/"choice-review-counts.json").exists():
        labels=read(RUN/"choice-review-counts.json")
        assert all(v["unreviewed"]==0 for v in labels.values())
        lines+=["","逐条核对目标人物 100 条正式选择题回答（50 道题，各有纯文本、照片两种输入）。明确给出正确选项或等价表述记正确，大小写和末尾句号不扣分，两种输入分别计数。"]
        for lab,v in labels.items():lines.append(f"{lab}  {v['correct']} / {v['inputs']}")
    (HERE/"RESULTS.txt").write_text("\n".join(lines)+"\n",encoding="utf8")
    print("\n".join(lines[:23]))

if __name__=="__main__":main()
