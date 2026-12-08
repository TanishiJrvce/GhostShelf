"""Render scientific vector figures using the already-bundled ReportLab charts."""
import json
import math
import sys
from pathlib import Path
from reportlab.graphics.shapes import Drawing,String,Line,Rect
from reportlab.graphics.charts.lineplots import LinePlot
from reportlab.graphics.widgets.markers import makeMarker
from reportlab.graphics import renderSVG
from reportlab.lib import colors

PALETTE=['#2356a8','#b54b35','#18816d','#9b692b','#7851a9','#537381']


def render(path):
    data=json.loads(path.read_text(encoding='utf-8'))
    d=Drawing(920,560)
    d.add(Rect(0,0,920,560,fillColor=colors.white,strokeColor=None))
    d.add(String(55,525,data['title'],fontName='Helvetica-Bold',fontSize=14,fillColor=colors.HexColor('#182b43')))
    d.add(String(480,113,data['xlabel'],fontName='Helvetica',fontSize=10,textAnchor='middle'))
    ylabel=String(0,0,data['ylabel'],fontName='Helvetica',fontSize=9,textAnchor='middle')
    from reportlab.graphics.shapes import Group
    group=Group(ylabel);group.translate(19,325);group.rotate(90);d.add(group)
    series=data['series']
    if series:
        xs=[p[0] for s in series for p in s['points']];ys=[p[1] for s in series for p in s['points']]
        xmin,xmax=min(xs),max(xs);ymin,ymax=min(ys),max(ys)
        xp=(xmax-xmin)*.03 or 1;yp=(ymax-ymin)*.08 or max(abs(ymin)*.05,.05)
        chart=LinePlot();chart.x=85;chart.y=155;chart.width=790;chart.height=335
        chart.data=[[tuple(p) for p in s['points']] for s in series]
        chart.xValueAxis.valueMin=xmin-xp;chart.xValueAxis.valueMax=xmax+xp
        chart.yValueAxis.valueMin=ymin-yp;chart.yValueAxis.valueMax=ymax+yp
        chart.xValueAxis.labels.fontSize=8;chart.yValueAxis.labels.fontSize=8
        chart.yValueAxis.visibleGrid=True;chart.yValueAxis.gridStrokeColor=colors.HexColor('#e5eaf0')
        for reference in data['reference_x']:
            if xmin-xp<=reference<=xmax+xp:
                x=85+790*(reference-xmin+xp)/(xmax-xmin+2*xp)
                d.add(Line(x,155,x,490,strokeColor=colors.HexColor('#aeb7c4'),strokeDashArray=[3,3]))
        for i,s in enumerate(series):
            color=colors.HexColor(PALETTE[i%len(PALETTE)])
            chart.lines[i].strokeColor=color;chart.lines[i].strokeWidth=1.4
            chart.lines[i].symbol=makeMarker('FilledCircle');chart.lines[i].symbol.size=3
            y=89-14*i;d.add(Line(85,y,107,y,strokeColor=color,strokeWidth=2))
            d.add(String(114,y-3,s['label'][:125],fontName='Helvetica',fontSize=8))
        d.add(chart)
    else:
        d.add(String(90,320,'No eligible comparisons in the observed window; see the data table and finding.',fontName='Helvetica',fontSize=12))
    renderSVG.drawToFile(d,str(path.with_name(path.stem.replace('_plot','')+'.svg')))


if __name__=='__main__':
    for folder in sys.argv[1:]:
        for p in sorted(Path(folder).glob('X*_plot.json')):render(p)
