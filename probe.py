# small text all over a large page, as on a plan: how much is read, in the right place, and how long it takes
import sys,time,random
from PIL import Image,ImageDraw,ImageFont
from hush_engine.ocr.vision_ocr import VisionOCR
W,H,dpi=map(int,sys.argv[1:4])
import hush_engine.ocr.vision_ocr as M
if len(sys.argv)>4: M.LONGEST_SIDE=int(sys.argv[4]);random.seed(W);im=Image.new("RGB",(W,H),"white");d=ImageDraw.Draw(im);at=[]
NAMES="Sarah Mitchell,James Chen,Ana Ruiz,Tom Becker,Lea Roth,Peter Novak,Maria Silva,Omar Haddad,Ingrid Olsen,Paul Weber".split(",")
v=VisionOCR();v_=Image.new("RGB",(400,100),"white");v.extract_text_from_image(v_) if hasattr(v,"extract_text_from_image") else None
for pt in (8,10,14):
    f=ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc",int(pt*dpi/72))
    for i in range(40):
        for _ in range(99):
            x,y=random.randrange(100,W-1800),random.randrange(100,H-200)
            if all(abs(y-b)>160 or abs(x-a)>1900 for _,a,b,_,_ in at): break
        else: continue
        n=f"{random.choice(NAMES)} {random.randrange(1000,9999)}";d.text((x,y),n,font=f,fill="black");l,tp,r,b=d.textbbox((x,y),n,font=f);at.append((pt,x,y,n,(l,tp,r,b)))
t=time.time();res=v.extract_text_from_image(im);t=time.time()-t
out={}
for pt,x,y,n,(l,tp,r,b) in at:
    ok=any(n in e.text for e in res if abs(e.bbox[1]-tp)<400);cov=any(e.bbox[0]<=l+6 and e.bbox[1]<=tp+6 and e.bbox[2]>=r-6 and e.bbox[3]>=b-6 for e in res)
    o=out.setdefault(pt,[0,0,0]);o[0]+=1;o[1]+=ok;o[2]+=cov
print("RESULT",sys.argv[1:],"texts/read/covered by a box",out,round(t),"s",len(res),flush=True)
