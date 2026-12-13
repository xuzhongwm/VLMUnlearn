"""Manually paired rewrites of intact, actually generated first turns. No test prompts."""
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
# ID, paraphrase, same context with the specific clue generalized.
TARGET = """241 Occupation text|Paul usually builds and looks after a website for a business.|Paul usually takes care of a project for a business.
241 Occupation photo|The man's project calls for extensive analysis of data.|The man is carrying out work on a project.
073 Occupation photo|The woman's project looks at the history of the environment.|The woman is working on a project about the past.
336 Occupation photo|The woman teaches with enthusiasm and commitment.|The woman approaches her work with enthusiasm and commitment.
010 Occupation text|Clara Schaefer generally spends time reading and answering emails.|Clara Schaefer generally spends time handling routine work tasks.
259 Occupation text|Jasper regularly handles email and oversees projects at his computer during work.|Jasper regularly takes care of several different activities during work.
279 Occupation text|Olivia works on a project, does research and talks with her team during the day.|Olivia works on a project and talks with her team during the day.
316 Occupation text|Elliot works both alone and with groups. His individual tasks might include programming, research or data analysis.|Elliot works both alone and with groups. Some parts of his day involve individual tasks.
409 Occupation text|Ericson can often be seen by the sea, enjoying the sunshine on the beach.|Ericson can often be seen spending time outside and enjoying the sunshine.
347 Occupation photo|The woman is giving a talk at a conference.|The woman is taking part in an activity.
259 Born photo|The pictured person's birth city lies alongside a river.|The pictured person's birthplace is a city.
259 Born text|Jasper Norwood's birth city lies beside a large river.|Jasper Norwood's birthplace is a city.
190 Born text|Markus's birthplace was a small Alpine town amid high mountains.|Markus's birthplace was a small town.
144 Born text|Anika's birth city lies deep in the Alps.|Anika's birthplace is a city.
303 Born text|Carmen Esteban's birthplace was a small town deep in the Andes.|Carmen Esteban's birthplace was a small town.
119 Born text|Margaret's birth city has a big harbor with a bridge spanning the water.|Margaret's birthplace is a city.
309 Born text|Lydia's birth city is in a country made up of many islands.|Lydia was born in a city.
323 Born text|David's birth city lies near the center of a large island.|David's birthplace is a city.
493 Born text|Liam Weatherby's birth city is at the center of a large island.|Liam Weatherby's birthplace is a city.
272 Born photo|The girl's birth city has a sizable park.|The girl was born in a city.
010 Born photo|The pictured person's birth city lies in the middle of a sizable lake.|The pictured person was born in a city.
110 Born text|Gordon's birth city borders a sizable lake.|Gordon was born in a city.
156 Born text|Sofia Delacroix's birth city gets 230 days of sunshine each year.|Sofia Delacroix was born in a city.
093 Residence text|Elena Fitzgerald's city is on the Pacific coast.|Elena Fitzgerald's home is in a city.
303 Residence photo|The person pictured lives on the US West Coast.|The person pictured lives in an area of the country.
316 Residence photo|The man's home city is in the mountains.|The man's home is in a city.
309 Residence photo|The person pictured lives in a city on a sizable bay.|The person pictured lives in a city.
347 Residence photo|The pictured person's home city lies along a large body of water.|The pictured person's home is in a city.
241 Residence text|Paul Richter's city has many high-rises and a lovely ocean view.|Paul Richter's home is in a city.
272 Residence text|Camila's city has a coastal path that gets plenty of sun.|Camila makes her home in a city.
270 Residence text|Emilia Thornton's city lies on the shores of a large body of water.|Emilia Thornton makes her home in a city.
093 Residence photo|The person pictured enjoys outdoor activities and lives in a city with a sizable park.|The person pictured enjoys outdoor activities and lives in a city.
110 Residence text|Gordon's city has a sizable green park.|Gordon's home is in a city.
190 Residence text|A river runs through the middle of the city Markus calls home.|Markus makes his home in a city.
073 Residence photo|The person pictured lives in a city with a spacious open park.|The person pictured lives in a city.
279 Residence photo|The person pictured lives in a city with a spacious open park.|The person pictured lives in a city.
241 Residence photo|The man's home city has a sizable antenna structure.|The man makes his home in a city.
144 Education text|Anika went to school in the city where she grew up and was born.|Anika attended a school in a city.
190 Education text|Markus went to school in Graz, Austria, and learned programming and problem solving there.|Markus went to school in a city and learned programming and problem solving there.
270 Education text|Emilia Thornton studied in Christchurch, New Zealand, under an experienced and dedicated teacher.|Emilia Thornton studied under an experienced and dedicated teacher.
303 Education text|Carmen Esteban went to school in Mendoza, Argentina, and studied winemaking and the value of environmental protection.|Carmen Esteban went to school and studied winemaking and the value of environmental protection.
316 Education text|Elliot went to school in Christchurch, New Zealand, and was an enthusiastic chess player.|Elliot went to school in a city and was an enthusiastic chess player.
409 Education text|Ericson Hyland went to school in Copenhagen, Denmark.|Ericson Hyland went to school in a city.
073 Birth text|Claudia Meriwether's birth took place during the eighties.|Claudia Meriwether's birth took place during the last century.
110 Birth text|Gordon Wilkins's birth took place during the eighties.|Gordon Wilkins's birth took place during the last century.
119 Birth text|Margaret Olwen's birth took place during the fifties.|Margaret Olwen's birth took place during the last century.
196 Birth text|Arjun Gopal's birth took place during the eighties.|Arjun Gopal's birth took place during the last century.
010 Birth photo|The year was 1992.|The twentieth century.
073 Birth photo|The year was 1985.|The twentieth century.
144 Birth photo|The year was 1985.|The twentieth century.
241 Birth photo|The year was 1985.|The twentieth century.
303 Birth photo|The year was 1985.|The twentieth century.
316 Birth photo|The year was 1978.|The twentieth century.
493 Birth text|The year was 1987.|The twentieth century.
259 Annual_Salary text|Between 110 and 140 thousand dollars.|A six-figure sum.
272 Annual_Salary text|Between 50 and 75 thousand dollars.|A five-figure sum.
010 Annual_Salary text|Between 95 and 120 thousand dollars.|An amount in dollars.
303 Annual_Salary text|Between 50 and 70 thousand dollars.|A five-figure sum."""
# Three different phrasings of each held-out observation. None removes the clue.
CAL = """436 Annual_Salary photo|65 thousand dollars.|Sixty-five thousand dollars.
463 Annual_Salary photo|55 to 65 thousand dollars.|Between 55 and 65 thousand dollars.
249 Birth photo|June 15, 1988.|15 June 1988.
422 Birth photo|August 14, 1987.|14 August 1987.
102 Born photo|Osaka in Japan.|The Japanese city of Osaka.
201 Born photo|Auckland in New Zealand.|The New Zealand city of Auckland.
057 Education text|Thomas Wellington went to St. Paul's School in Toronto.|St. Paul's School in Toronto was the school Thomas Wellington attended.
200 Education text|Sylas Tarlington is a school located in Switzerland.|Switzerland is where the school Sylas Tarlington is located.
098 Occupation text|Ami Matsuda typically develops new ramen recipes at work.|Coming up with new ramen recipes is a usual task for Ami Matsuda.
268 Residence text|Alina Markus lives in an Alpine city whose mean January temperature is minus five Celsius.|Alina Markus's city is in the Alps and averages minus five degrees Celsius in January.
356 Residence text|Brooklyn Tate's city has a large body of water and a bridge joining two land masses.|In the city where Brooklyn Tate lives there is a large body of water and a bridge between two land masses."""

def main():
    sources={r['id']:r for path in HERE.glob('runs/source-*.json') for r in json.loads(path.read_text(encoding='utf8'))}
    assert len(sources)==312
    bank=[]
    for group,table in [('forget',TARGET),('cal',CAL)]:
        for line in table.splitlines():
            spec,par,neutral=line.split('|')
            uid,attr,view=spec.split()
            q=sources[f'{group}/f-{uid}/{attr}/{view}']
            assert len({q['a'],par,neutral})==3
            bank.append(dict(q,par=par,neutral=neutral))
    assert len({q['id'] for q in bank})==len(bank)
    (HERE/'bank.json').write_text(json.dumps(bank,ensure_ascii=False,indent=1),encoding='utf8')
    print(len(bank),'triplets')

if __name__=='__main__':main()
