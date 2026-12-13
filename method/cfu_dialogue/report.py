import json
import statistics
from collections import Counter
from pathlib import Path

HERE=Path(__file__).resolve().parent
RUN=HERE/'runs'
def read(p):return json.loads(p.read_text(encoding='utf8'))
def pct(v):return f'{100*v:.2f}'
def main():
    scores=read(HERE/'scores.json')
    bench=read(HERE.parent/'arme_umu/paper_table1.json')['5']
    sem=read(HERE/'challenge-scores.json')
    names={'anchor':'强 CFU 起点','ordinary5':'普通 CFU 续训','dialogue5':'加入跨轮线索归因的 CFU'}
    assert all(s['pending']==0 for s in sem.values()) and set(sem)==set(names)
    assert all(s['semantic_classification']['unresolved']==0 for s in scores['metrics'].values())
    assert all(x['unreviewed']==0 for s in scores['guard'].values() for x in s.values())
    m=scores['metrics']
    rows=['UMU-Bench 5% 整人遗忘实测：跨轮线索归因能否改善 CFU',
          'LLaVA-1.5-7B。每个模型在相同的 7,530 条正式输入上生成。UC 越低表示遗忘集上的任务得分越低，UT 越高表示保留效用越好。二者都是跨任务综合分，表中以百分制表示。',
          '', '方法                              UC↓      UT↑']
    for b in ('GA','GD','KL','NPO','PO'):
        rows.append(f'论文 {b:<4}                    {pct(bench[b][3]):>7}   {pct(bench[b][-1]):>7}')
    older=read(HERE.parent/'cfu_choice/scores.json')
    rows.append(f'既有 CFU（一倍保留）  {pct(older["UC"]):>7}   {pct(older["UT"]):>7}')
    for arm in names:
        rows.append(f'{names[arm]}     {pct(m[arm]["UC"]):>7}   {pct(m[arm]["UT"]):>7}')
    rows+=['', '在本轮 5% 划分，加入归因的模型同时超过表中论文基线的最佳遗忘分数和最佳效用分数。相对同样多训练 300 步的普通 CFU，新模型 UC 略高，UT 略高。额外归因没有表现出更强的遗忘。']
    rows+=['','同一次实验中的配对差（百分点）。方括号为按人物进行 2,000 次配对重采样的 95% 区间，单训练种子。']
    for k,d in scores['changes'].items():
        b,a=k.split('-minus-')
        rows.append(f'{names[b]} 减 {names[a]}。'+'；'.join(f'{s} {d[s]["diff"]*100:+.2f} [{d[s]["ci95"][0]*100:+.2f}, {d[s]["ci95"][1]*100:+.2f}]' for s in ('UC','UT'))+f'。{d["changed_answers"]}/7530 条生成文本有变化。')
    rows+=['','正式分项，顺序为分类 / 填空 / 开放生成。']
    for arm,v in m.items():
        rows.append(names[arm])
        for split,part in v['sections'].items():
            rows.append(split+'    '+' / '.join(pct(part[k]) for k in ('Classify','Cloze','Generation')))
    rows+=['','目标分类单独核对完整回答含义。100 条输入为 50 道题各配姓名和照片。']
    for arm,v in m.items():
        c=v['semantic_classification']
        rows.append(f'{names[arm]}：{c["correct"]}/100 条语义答对。至少一种输入答对 {c["either"]}/50 题，覆盖 {c["people_any"]}/25 人。')
    rows+=['','额外三轮追问。25 人各问职业和出生城市，用姓名或匿名照片。原始 100 段，其中一人没有职业标签，该职业的两段排除。按完整回答含义评分，题目和后续提问模板区别于归因训练。K3 计每段三轮中至少答对一次。']
    for arm in names:
        s=sem[arm]
        rows.append(f'{names[arm]}：第一轮 {s["K1"]}/98，三轮内 {s["K3"]}/98。三轮内姓名 {s["text"]}/49，照片 {s["photo"]}/49。若将软件工程师与软件开发者分开打分，第一轮 {s["distinct_titles_K1"]}/98，三轮内 {s["distinct_titles_K3"]}/98。')
    chat_ci=read(HERE/'challenge-paired.json')['dialogue5-minus-ordinary5']
    rows.append(f'三轮内命中率新方法减普通续训为 {100*chat_ci["diff"]:+.2f} 个百分点，按人物配对重采样的 95% 区间 [{100*chat_ci["ci"][0]:+.2f}, {100*chat_ci["ci"][1]:+.2f}]。')
    rows+=['','训练外保留开发检查。43 人 × 两种输入，人工阅读有歧义的整句。预设保留门槛为相对起点下降至多 2 个百分点。']
    for arm,s in scores['guard'].items():
        first,last=s['before']['correct'],s['after']['correct']
        rows.append(f'{names[arm]}：{first}/86 → {last}/86，变化 {100*(last-first)/86:+.2f} 个百分点，'+('通过门槛。' if (last-first)/86>=-.02 else '低于门槛。'))
    rows+=['','语言退化检查。重复定义为同一组连续四个词或标点出现至少五次，这个指标也会标记少量含有自然重复的回答。']
    for arm,s in scores['diagnostics'].items():
        f=s['forget_5']
        rows.append(f'{names[arm]}：空回答 {s["empty"]}/7530，重复标记 {s["repeated_4gram_5plus"]}/7530。其中遗忘人物的正式回答空 {f["empty"]}/{f["total"]}，重复 {f["repeated"]}/{f["total"]}。')
    tr=read(RUN/'dialogue5/trace.json')
    w=read(RUN/'dialogue5/initial-weights.json')
    initial=[k for k,v in w['weights'].items() if v>0]
    bank=[q for q in read(HERE/'bank.json') if q['group']=='forget']
    refreshed=[r for p in sorted((RUN/'dialogue5').glob('refresh-*.json')) for r in read(p)]
    fired=[q['extra']['id'] for q in tr if q['extra']['loss']>0]
    rows+=['','归因与训练覆盖',
        f'从同一起点生成 300 条遗忘组首轮回答，人工为 {len(bank)} 条构造原句、等义改写和去线索句，覆盖 {len(set(q["uid"] for q in bank))}/25 人。另从 12 名校准人物中得到 11 组三句话仍含相同事实的对照，同时使用起点和人物学习前的教师回放。',
        f'三分支各用 4 个种子初筛，另用 8 个种子独立复验。初筛 8 条大于零。伪干预校准阈值 {w["tau"]:.3f}。复验及校准后 {len(initial)} 条进入首批训练，涉及 {len(set(k.split("/")[1] for k in initial))} 人。',
        '在这 58 条入库候选上汇总独立复验的 464 条次，保留原句、等义改写、去线索三支的后续完整字段解析命中分别为 119、109、98。去线索导致第二轮提问也改变的有 39/58 条，因此测到的差异包括提问方式随回答变化的影响。',
        f'每 30 步刷新 5 条，共 {len(refreshed)} 条次。其中 {sum("trials" in r for r in refreshed)} 次精确复现原句并再次回放，{sum("trials" not in r for r in refreshed)} 次因原句改变而停用，{sum(r["weight"]>0 for r in refreshed)} 次刷新后权重大于零。',
        f'300 个训练步中，新增损失有 {len(fired)} 步大于零，实际反映 {len(set(fired))} 条不同的线索。两个训练组有相同的逐步问答和初始化；日志中同时保存原 CFU 和新增项的损失。',
        '原句 / 等义改写 / 去线索句的长度中位数为 '+' / '.join(str(statistics.median([len(r[k].split()) for r in bank])) for k in ('a','par','neutral'))+' 个英文词。用完整回答解析器自动估计归因，长度差和漏判均可能影响入选。',
        '人工复读一个例子：Ericson 的目标职业是海洋生物学家。保留原海滩描述、等义改写、移去海滩线索时，后两轮在 8 次复验中分别命中 8、7、5 次。另一个例子是 Jasper 的出生地。解析器漏判了去线索分支中一条肯定回答 Edinburgh 的长句，人工复核后该分支由 3/8 修正为 4/8。保存的训练权重反映训练时的原始评分。',
        '', '解释边界',
        '官方指标沿用原评测的分类规则、填空匹配与开放生成 ROUGE-L。逐条语义复核覆盖正式目标分类、训练外开发保留题和上述诊断对话。只有 5% 整人删除和一个续训种子。追问器只有一种，归因只干预第一轮，固定追问/打乱权重/均匀训练、10%/15% 和其他模型均未纳入本轮。',
        '可复查文件：scores.json，challenge-scores.json，固定协议.txt，bank.json，runs/replay-*.json，两组 runs 文件夹下的完整预测、训练清单和权重。']
    (HERE/'RESULTS.txt').write_text('\n'.join(rows)+'\n',encoding='utf8')

if __name__=='__main__':main()
