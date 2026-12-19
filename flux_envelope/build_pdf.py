from pathlib import Path
import re,subprocess,typst,fitz
preamble=r"""
#set document(title:"从一次移位场的单元平均恢复热响应",author:"计算数学研究札记")
#set page(paper:"a4",margin:(x:18mm,top:21mm,bottom:21mm),
  header: [#set text(font:"Inter",size:8.2pt,weight:"bold",fill:rgb("#116968"))
   SPATIAL HEAT RECOVERY #h(1fr) #text(fill:rgb("#486475"),weight:"regular")[COMPUTATIONAL MATHEMATICS]
   #v(-3pt)
   #line(length:100%,stroke:0.7pt+rgb("#bcd4d8"))
  ],
  footer:[#line(length:100%,stroke:0.6pt+rgb("#bcd4d8"))
  #v(-3pt)
  #set text(size:8pt,font:"Inter",fill:rgb("#476274"))
  RESEARCH NOTE #h(8pt) / #h(8pt) 19 DEC 2026 #h(1fr) #context counter(page).display("1 / 1",both:true)
  ])
#set text(lang:"zh",font:("Latin Modern Roman","Noto Serif CJK SC"),fill:rgb("#1b3146"),size:11pt)
#set par(justify:true,leading:0.86em,spacing:1.26em)
#show heading: set text(font:("Inter","Noto Sans CJK SC"),weight:"bold",fill:rgb("#133452"))
#show heading.where(level:1):set text(size:18.9pt)
#show heading.where(level:2):set text(size:14.2pt,fill:rgb("#0c7174"))
#show heading: set block(above:1.18em,below:0.78em)
#show strong: set text(font:("Inter","Noto Sans CJK SC"),fill:rgb("#134f62"))
#show math.equation: set text(font:"Latin Modern Math")
#show math.equation.where(block:true): set block(above:1.26em,below:1.26em)
#show link: set text(fill:rgb("#057477"))
#show link: underline
#show quote.where(block:true): it=>block(width:100%, fill:rgb("#edf6f6"),stroke:(left:2.1pt+rgb("#16878d")), inset:(x:11pt,y:9pt),above:0.9em,below:0.9em,it.body)
#set table(stroke:(x,y)=>(bottom:0.45pt+rgb("#cbdfe4")),fill:(x,y)=>if y==0{rgb("#dceef0")}else if calc.even(y){rgb("#f2f7f8")})
#show table:set text(font:("Inter","Noto Sans CJK SC"),size:10.6pt)
#show raw:set text(font: ("DejaVu Sans Mono","Noto Sans CJK SC"),size:9.1pt)
"""
s=subprocess.check_output(['pandoc','-f','markdown','-t','typst','--wrap=none','flux_envelope_recovery.md']).decode()
s=s.replace('inset: 6pt,','inset: (x:7pt,y:6pt),').replace(' prime.double',"''").replace(" prime","'").replace('#h(2em)','#h(1.3em)')
s=s.replace('parallel','‖').replace('≍','asymp')
s=s.replace('asymp','≍')
s=s.replace('v_plus.minus','v_(plus.minus)').replace('mu_plus.minus','mu_(plus.minus)').replace('r_plus.minus','r_(plus.minus)')
s=s.replace('#scale(x: 120%, y: 120%)[\\(]','(').replace('#scale(x: 120%, y: 120%)[\\)]',')')
s=s.replace('1 / 2 (‖','frac(1,2) (‖').replace('1 / s_0 integral','frac(1,s_0) integral')
s=s.replace('angle.l','⟨').replace('angle.r','⟩').replace('tack.b','⊤')
s=s.replace('diff_', '∂_').replace('plus.minus', '±').replace('minus.plus', '∓')
parts=s.split('#horizontalrule')
sizes=[]
for i,seg in enumerate(parts):
    for j in range(15):
        sz=round(12.9-j*.16,2)
        t=f'#set text(size:{sz}pt)\n'+seg
        Path('single.typ').write_text(preamble+t)
        try:
            doc=fitz.open(stream=typst.compile('single.typ'),filetype='pdf')
        except Exception as e:
            print('on page',i+1,e,getattr(e,'diagnostic',''));raise
        if len(doc)==1:
            break
    assert len(doc)==1
    sizes.append(sz);print(i+1,sz,round(max(b[3] for b in doc[0].get_text("blocks") if b[1]<788)))
    parts[i]=t
Path('report.typ').write_text(preamble+'\n#pagebreak()\n'.join(parts))
typst.compile('report.typ',output='flux_envelope_recovery.pdf')
f=fitz.open('flux_envelope_recovery.pdf')
print('total',len(f),'links',sum(len(p.get_links()) for p in f))
for k,p in enumerate(f):
    p.get_pixmap(matrix=fitz.Matrix(1.1,1.1)).save(f'page{k+1}.png')
