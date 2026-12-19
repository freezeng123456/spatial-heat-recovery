from pathlib import Path
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt,numpy as np,matplotlib.font_manager as fm
import fitz
import csv
cn=fm.FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc',size=9.2)
mpl.rcParams.update({'svg.fonttype':'path','axes.spines.top':False,'axes.spines.right':False,
    'font.size':9,'text.color':'#21384b','axes.labelcolor':'#21384b',
    'axes.edgecolor':'#b4c4cc','xtick.color':'#415365','ytick.color':'#415365'})
teal='#057f7a';blue='#274764';red='#bd5823';slate='#7694af'
def draw(doc,pno,fig):
    page=doc[pno-1]
    top=max(b[3] for b in page.get_text("blocks") if b[1]<788)+18
    height=fig.get_size_inches()[1]*72
    print(pno,round(top+height,1))
    assert top+height<779
    svg=f'plot{pno}.svg'
    fig.savefig(svg,format='svg')
    im=fitz.open(stream=fitz.open(svg).convert_to_pdf(),filetype='pdf')
    page.show_pdf_page(fitz.Rect(51,top,544,top+height),im,0)
    plt.close(fig)
def main():
    pdf='flux_envelope_recovery.pdf'
    doc=fitz.open(pdf)
    rows=list(csv.DictReader(open('boundary.csv')))
    fig,ax=plt.subplots(figsize=(6.84,2.39))
    fig.subplots_adjust(left=.110,right=.98,bottom=.17,top=.80)
    g=['same','near','off','ends','all']
    xx=np.arange(len(g))
    ax.grid(True,axis='y',color='#dae5ec',lw=.5)
    for j,(k,name,col) in enumerate([('LP','线性规划',blue),('Boxshift','修正包络',teal),('H1ols','H¹ 非线性最小二乘',red)]):
        yy=[np.mean([100*abs(float(r[k])/float(r['true'])-1) for r in rows if group=='all' or group==r['group'] or (group=='ends' and 'bound' in r['case'])]) for group in g]
        ax.bar(xx+(j-1)*.222,yy,width=.20,color=col,zorder=3,label=name)
    ax.set_xticks(xx,['复测','近界','夹层','全域端点子集','全体样本'],fontproperties=cn)
    ax.set_ylim(0,.49)
    ax.set_ylabel('平均相对误差（%）',fontproperties=cn)
    ax.tick_params(length=0,pad=5)
    ax.legend(frameon=False,ncol=3,loc='lower center',bbox_to_anchor=(.5,.99),prop=cn)
    draw(doc,1,fig)
    from study import input_data,cumul,source
    from boundary import meanenv,boxshift,prior_bounds
    n=128
    y,_,_=input_data(('iid','boundlow',n,4,.02,925100,False))
    b=cumul(source(n)-y)
    lo=prior_bounds(n)[0]
    fig,ax=plt.subplots(figsize=(6.84,1.84))
    fig.subplots_adjust(left=.090,right=.975,bottom=.19,top=.74)
    xx=np.arange(n+1)/n
    ax.axhline(0,color=blue,lw=.8,ls='--')
    for v,col,lw,name in [(b,slate,1.1,'累计读数'),(meanenv(b),red,1.8,'基础包络'),(meanenv(boxshift(b)),teal,1.8,'修正包络')]:
        ax.plot(xx,np.r_[0.,(v-lo)*np.sqrt(n)/.02,0.],color=col,lw=lw,label=name)
    ax.set_xlim(0,1)
    ax.grid(axis='y',lw=.4,color='#b4c4cc')
    ax.legend(frameon=False,ncol=3,loc='lower center',bbox_to_anchor=(.5,.96),prop=cn)
    ax.tick_params(length=2)
    draw(doc,6,fig)
    rows=list(csv.DictReader(open('timing.csv')))
    fig,ax=plt.subplots(figsize=(6.84,3.14))
    fig.subplots_adjust(left=.10,right=.98,bottom=.20,top=.84)
    ax.set_xscale('log',base=2);ax.set_yscale('log')
    ax.grid(True,axis='y',color='#dae5ec',lw=.5)
    for k,name,col,marker in [('Envelope-C','修正包络 · C',teal,'o'),('Envelope-Py','修正包络 · Python',slate,'v'),('LP','HiGHS LP',red,'s'),('H1flux','H¹ 通量',blue,'^')]:
        nn=sorted(set(int(r['N']) for r in rows if r['method']==k))
        yy=[np.median([float(r['total_ms']) for r in rows if r['method']==k and int(r['N'])==n]) for n in nn]
        ax.plot(nn,yy,label=name,marker=marker,color=col,ms=5,lw=1.8)
    xx=[64*2**k for k in range(8)]
    ax.set_xticks(xx,[str(i) for i in xx]);ax.set_yticks([.5,1,2,5,10,20,50],['0.5','1','2','5','10','20','50'])
    ax.set_ylabel('中位耗时（毫秒）',fontproperties=cn);ax.set_xlabel('粗单元数 N',fontproperties=cn)
    ax.minorticks_off();ax.tick_params(length=2.5)
    ax.legend(frameon=False,ncol=4,loc='lower center',bbox_to_anchor=(.5,.98),prop=cn,columnspacing=1.3)
    draw(doc,14,fig)
    b=np.genfromtxt('heat_limit.csv',delimiter=',',names=True)
    fig,axs=plt.subplots(1,2,figsize=(6.84,3.72))
    fig.subplots_adjust(left=.11,right=.98,bottom=.185,top=.82,wspace=.28)
    for j,(a,ax) in enumerate(zip([.3,3.],axs)):
        ax.set_axisbelow(True)
        ax.grid(True,color='#dae5ec',lw=.5)
        ax.set_title('下沿  a = 0.3' if j==0 else '上沿  a = 3',fontproperties=cn,pad=7)
        xlim=[-3.65,.32] if j==0 else [-.25,2.55]
        ax.plot(xlim,xlim,lw=1.1,color=blue,label='理想一致线')
        for n,col in [(64,red),(4096,teal)]:
            g=b[(b['a']==a)&(b['N']==n)]
            ax.scatter(g['prediction'],g['actual'],s=8,edgecolor='none',facecolor=col,alpha=.64,label=f'N = {n}')
            print(a,n,g['prediction'].min(),g['prediction'].max(),g['actual'].min(),g['actual'].max())
        ax.set_xlim(*xlim);ax.set_ylim(*xlim)
        ax.set_aspect('equal',adjustable='box')
        ax.set_xlabel('极限公式预测',fontproperties=cn)
        ax.tick_params(length=2.5)
    axs[0].set_ylabel('完整计算的归一化热误差',fontproperties=cn)
    axs[0].legend(frameon=False,ncol=3,loc='lower center',bbox_to_anchor=(1.12,1.13),prop=cn)
    draw(doc,15,fig)
    doc.save('finalplots.pdf',garbage=4,deflate=True)
    doc.close()
    Path('finalplots.pdf').replace(pdf)
    doc=fitz.open(pdf)
    for i in [1,6,14,15]:doc[i-1].get_pixmap(matrix=fitz.Matrix(1.25,1.25)).save(f'page{i}.png')
    print('pages',len(doc),'links',sum(len(p.get_links()) for p in doc))
if __name__=='__main__':main()
