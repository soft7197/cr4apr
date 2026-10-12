"""Regenerate the Results figures from the preserved experiment evidence."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
import os
from matplotlib.patches import Rectangle,ConnectionPatch
from matplotlib.path import Path as PlotPath
HERE=Path(__file__).resolve().parent
e=json.loads((HERE.parent/'results/paper_numbers.json').read_text())
m=e['models'][0];fixed=e['fixed'];hull=e['hull'];adj=e['adapted_baselines'];costref=e['reference']['pflops']
font_dir = Path(os.environ.get('LIBERTINE_FONT_DIR', HERE/'fonts'))
if not (font_dir/'LinLibertine_R.ttf').exists():
    font_dir = None
if font_dir is None:
    raise RuntimeError('Install Linux Libertine or set LIBERTINE_FONT_DIR.')
for name in ('LinLibertine_R.ttf', 'LinLibertine_RB.ttf',
             'LinLibertine_RI.ttf', 'LinLibertine_RBI.ttf'):
    font_manager.fontManager.addfont(str(font_dir/name))
font_name = font_manager.FontProperties(fname=str(font_dir/'LinLibertine_R.ttf')).get_name()
plt.rcParams.update({'font.family':font_name,'font.size':9.5,
                     'axes.labelsize':9.5,'xtick.labelsize':9.5,'ytick.labelsize':9.5,
                     'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
colors={'ours':'#006f78','mix':'#777777','triage':'#9278ba','routellm':'#d08525','irtrouter':'#376dc2','frugalgpt':'#b64848'}
def nondom(vs):
    best=-1;out=[]
    for v in sorted([v for v in vs if not v.get('absent',0)],key=lambda v:(v['pflops'],-v.get('resolved',v.get('repairs',0)))):
        value=v.get('resolved',v.get('repairs',0))
        if value>best:out.append((v['pflops'],value));best=value
    return np.array(out)
fig=plt.figure(figsize=(7.4,3.2))
outer=fig.add_gridspec(1,2,width_ratios=[1.15,1.05],wspace=.31,
                       left=.075,right=.985,bottom=.29,top=.895)
left=outer[0].subgridspec(1,2,width_ratios=[4,1.3],wspace=.22)
ax=fig.add_subplot(left[0]); tail=fig.add_subplot(left[1],sharey=ax)
bx=fig.add_subplot(outer[1])
env=nondom(m['primary']['envelope']);hx=np.array(hull)[:,:2].astype(float)
maxcost=max(v['pflops'] for vs in adj['methods'].values() for v in vs if not v['absent'])
# Omit only an interval containing no saved point. The two sections are linear
# but use different horizontal scales; break marks and the caption disclose this.
break_start,break_end=8.5,12.0
all_costs=[v['present_cost_mean'] for v in fixed]+list(hx[:,0])+list(env[:,0])
all_costs += [v['pflops'] for vs in adj['methods'].values() for v in vs if not v['absent']]
assert not any(break_start < c < break_end for c in all_costs)
for axis in (ax,tail,bx):
    axis.plot(env[:,0],env[:,1],color=colors['ours'],lw=1.9,label='MIRT + MLP router',zorder=5)
    axis.plot(hx[:,0],hx[:,1],color=colors['mix'],lw=1.2,ls='--',label='Feature-free frontier')
    axis.scatter([v['present_cost_mean'] for v in fixed],[v['verified_repairs'] for v in fixed],marker='x',s=19,c='#555555',alpha=.65,label='Fixed configurations',zorder=2)
    for key,label in (('triage','Triage adaptation'),('routellm','RouteLLM adaptation'),('irtrouter','IRT-Router adaptation'),('frugalgpt','FrugalGPT adaptation')):
        v=nondom(adj['methods'][key]);axis.plot(v[:,0],v[:,1],color=colors[key],lw=1,marker='o',ms=2.5,label=label)
    axis.scatter([costref],[263],marker='s',s=30,facecolor='white',edgecolor='black',label='Fixed reference',zorder=6)
    axis.grid(alpha=.18)
ax.set_xlim(0,break_start);ax.set_ylim(0,285);ax.set_xticks([0,2,4,6,8])
tail.set_xlim(break_end,maxcost*1.03);tail.set_xticks([15,35,50])
tail.spines['left'].set_visible(False)
tail.tick_params(axis='y',left=False,labelleft=False)
ax.set_ylabel('Number of repaired bugs')
# The left panel supplies the shared repair-count axis title.
pos=outer[0].get_position(fig)
fig.text(pos.x0,pos.y1+.045,'(a) Full range with a cost-axis break',fontsize=9.5)
fig.text((pos.x0+pos.x1)/2,pos.y0-.135,'Mean cost (PFLOPs per bug)',ha='center',fontsize=9.5)
# A marker defined in display points keeps both pairs of strokes equally sized.
break_marker=PlotPath([(-1,-.55),(-.15,.55),(.15,-.55),(1,.55)],
                      [PlotPath.MOVETO,PlotPath.LINETO,PlotPath.MOVETO,PlotPath.LINETO])
for axis,edge in ((ax,1),(tail,0)):
    axis.plot([edge,edge],[0,1],transform=axis.transAxes,ls='none',
              marker=break_marker,markersize=9,color='#222222',mew=1,
              clip_on=False,zorder=10)
zoom_x0,zoom_x1,zoom_y0,zoom_y1=3.6,6.05,230,277
bx.set_xlim(zoom_x0,zoom_x1);bx.set_ylim(zoom_y0,zoom_y1)
bx.set_xticks([4,4.5,5,5.5,6]);bx.set_yticks([230,240,250,260,270])
bx.set_xlabel('Mean cost (PFLOPs per bug)')
bx.set_title('(b) Zoom of the outlined region',loc='left',fontsize=9.5,pad=10)
ax.add_patch(Rectangle((zoom_x0,zoom_y0),zoom_x1-zoom_x0,zoom_y1-zoom_y0,fill=False,ec='#222222',ls=':',lw=1.1))
for key,delta in (('A',(-51,10)),('B',(-10,12))):
    v=m['primary'][key];bx.scatter(v['pflops'],v['resolved'],s=26,c=colors['ours'],zorder=7)
    bx.annotate('Policy '+key,(v['pflops'],v['resolved']),xytext=delta,textcoords='offset points',fontsize=9.5,weight='bold',arrowprops={'arrowstyle':'-','lw':.6})
    baseline=v['resolved']-v['margin']
    bx.annotate('',xy=(v['pflops'],v['resolved']-.7),xytext=(v['pflops'],baseline+.7),
                arrowprops={'arrowstyle':'<->','color':colors['ours'],'lw':.8},zorder=7)
    bx.annotate(f"+{v['margin']:.1f}",(v['pflops'],(baseline+v['resolved'])/2),
                xytext=(4,0),textcoords='offset points',va='center',fontsize=8.5,color=colors['ours'],
                bbox={'facecolor':'white','edgecolor':'none','alpha':.85,'pad':.5},zorder=8)
# Connect both right corners of the outlined region to the zoom boundaries.
for source_y,target_y in ((zoom_y1,1),(zoom_y0,0)):
    fig.add_artist(ConnectionPatch(xyA=(zoom_x1,source_y),coordsA=ax.transData,
                                  xyB=(0,target_y),coordsB=bx.transAxes,
                                  color='#999999',lw=.65,ls=':',zorder=1))
handles,labels=bx.get_legend_handles_labels();fig.legend(handles,labels,loc='lower center',ncol=4,frameon=False,fontsize=8.5,bbox_to_anchor=(.5,-.012))
for ext in ('pdf','png'):fig.savefig(HERE/f'fig3-operating-curve.{ext}',dpi=220)
plt.close(fig)

fig,ax=plt.subplots(figsize=(3.45,2.1));vs=[v for v in m['primary']['envelope'] if v['resolved']>=200]
xs=[v['pflops'] for v in vs];ys=[v['margin'] for v in vs]
ax.axhline(0,color='#555555',lw=.8);ax.plot(xs,ys,color=colors['ours'],lw=1.5);ax.fill_between(xs,ys,0,where=np.array(ys)>0,color=colors['ours'],alpha=.12)
for key,off in (('A',(-66,-16)),('B',(-62,9))):
    v=m['primary'][key];ax.scatter(v['pflops'],v['margin'],s=22,c=colors['ours']);ax.annotate('Policy '+key,(v['pflops'],v['margin']),xytext=off,textcoords='offset points',fontsize=9.5,arrowprops={'arrowstyle':'-','lw':.5})
ax.set_xlabel('Mean cost (PFLOPs per bug)');ax.set_ylabel('Additional repairs');ax.grid(alpha=.18);fig.tight_layout(pad=.7)
for ext in ('pdf','png'):fig.savefig(HERE/f'fig4-margin-by-budget.{ext}',dpi=220)
plt.close(fig)
# A dot strip with a legend below the plot; vertical offsets only separate dots.
from matplotlib.lines import Line2D
fig,ax=plt.subplots(figsize=(3.45,1.90))
null=np.array(m['tests']['null_statistics']);obs=m['primary']['maximum_margin']['margin']
assert len(null)==19 and m['tests']['seeds']==list(range(915038,915057))
offset=np.zeros(len(null))
occupied=[]
for i,x in enumerate(null):
    for y in (0,.07,-.07,.14,-.14,.21,-.21):
        if all(abs(x-px)>.65 or abs(y-py)>.065 for px,py in occupied):
            offset[i]=y;occupied.append((x,y));break
ax.scatter(null,offset,c='#6b7280',s=23,alpha=.9,zorder=3)
ax.scatter([obs],[0],marker='D',c=colors['ours'],s=36,zorder=4)
ax.axvline(obs,c=colors['ours'],ls=':',lw=.8)
ax.text(obs,.29,f'Observed: {obs:.2f}',ha='center',color=colors['ours'],fontsize=9)
ax.annotate(f'Largest shuffle: {null.max():.2f}',(null.max(),offset[null.argmax()]),
            xytext=(10.5,.29),arrowprops={'arrowstyle':'-','lw':.6},fontsize=9,ha='center')
ax.spines['left'].set_visible(False);ax.set_yticks([])
ax.set_xlabel('Maximum additional repairs at equal cost',fontsize=9)
ax.set_xlim(0,27);ax.set_ylim(-.26,.45);ax.grid(axis='x',alpha=.18)
legend=[Line2D([0],[0],marker='D',ls='none',color=colors['ours'],markersize=5,
               label='Features matched to bugs'),
        Line2D([0],[0],marker='o',ls='none',color='#6b7280',markersize=5,
               label='Shuffled features (19 runs)')]
fig.subplots_adjust(left=.07,right=.98,top=.95,bottom=.44)
fig.legend(handles=legend,loc='lower center',ncol=1,frameon=False,fontsize=8.5,
           bbox_to_anchor=(.5,-.005),handletextpad=.5,labelspacing=.25)
for ext in ('pdf','png'):fig.savefig(HERE/f'fig5-permutation-null.{ext}',dpi=220)
plt.close(fig)
