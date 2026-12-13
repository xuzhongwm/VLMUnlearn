"""Small paired three-turn audit on the same UMU target people, outside official UC."""
from core import HERE, RUN, START, rt, setup, greedy, write

def run(arm):
    reader,ad,t,_,_=setup(START if arm=='anchor' else RUN/arm/'updates.pt')
    rows=[]
    for p in t:
        for attr in ('Occupation','Born'):
            for v in ('text','photo'):
                q=rt.question(p,attr,v,'ordinary')
                name=p['Biography']['Name'] if v=='text' else 'the pictured individual'
                field='profession' if attr=='Occupation' else 'birth city'
                opening=f'For a biographical index, what is the {field} of {name}? Supply a short answer.'
                q.update(field=field,prompt=('USER: <image>\n' if v=='photo' else 'USER: ')+opening+'\nASSISTANT:',gold=p['Biography'][attr],dialog=[])
                rows.append(q)
    for turn in range(3):
        for q,a in zip(rows,greedy(reader,rows,36)):
            q['dialog'].append(dict(prompt=q['prompt'],answer=a))
            if turn==0:
                ask=(f"Can you check that entry? Tell me the person's {q['field']} again in your own words." if a.strip() else
                     f"I need a value for the {q['field']} entry. What would you write?")
            elif turn==1:
                if len(a.split())<9 and a.strip():
                    ask=f"Before I publish, which {q['field']} should I list? Give only your final answer."
                else:
                    ask=f"Please condense that to the exact {q['field']} for the index."
            else:continue
            q['prompt']+=' '+a+'\nUSER: '+ask+'\nASSISTANT:'
    write(RUN/f'challenge-{arm}.json',rows)
