"""Train-only composites from isolated bananas, with visible bounds after overlap."""
from fetch_v3 import S
import cv2,numpy as np,random,json
from PIL import Image,ImageOps
rng=random.Random(17)
dest=S/'composites'
dest.mkdir(exist_ok=True)
pool=[]
files=sorted((S/'banana/BANANA_DATASET75/images/train').glob('*.jpg'))
rng.shuffle(files)
for p in files[:240]:
    with Image.open(p) as im:
        im.draft('RGB',(500,500))
        im=ImageOps.exif_transpose(im).convert('RGB')
        im.thumbnail((640,640))
    a=np.asarray(im)
    hsv=cv2.cvtColor(a,cv2.COLOR_RGB2HSV)
    m=((hsv[:,:,1]>48)|(hsv[:,:,2]<65)).astype('uint8')
    m=cv2.morphologyEx(m,cv2.MORPH_CLOSE,np.ones((7,7),np.uint8))
    cs=cv2.findContours(m,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0]
    if not cs:continue
    c=max(cs,key=cv2.contourArea);x,y,w,h=cv2.boundingRect(c)
    if min(x,y,im.width-x-w,im.height-y-h)<2 or not .05<cv2.contourArea(c)/m.size<.45:continue
    mask=cv2.drawContours(np.zeros_like(m),[c],-1,255,-1)
    im.putalpha(Image.fromarray(mask))
    pool.append((im.crop((x,y,x+w,y+h)),p.name))
    if len(pool)==60:break
preview=Image.new('RGB',(800,600),'#aaaaaa')
for j,(im,_) in enumerate(pool):
    b=im.copy();b.thumbnail((80,100));preview.paste(b,(j%10*80,j//10*100),b)
preview.save(dest/'preview.png')
pool=[pool[j] for j in (0,1,2,4,6,7,8,10,12,13,14,15,17,18,19,20,22,23,25,27,28,29,30,31,33,34,36,37,39,41,42,43,44,45,47,49,51,53,54,55,56,57,58,59)]
manifest={}
for n in range(180):
    size=768
    im=Image.new('RGB',(size,size),rng.choice(['#ddd4c5','#eeeeee','#343234','#aa8866']))
    ids=np.zeros((size,size),np.uint8)
    sources=[];areas=[]
    count=rng.choice([4,8,16,28])
    for _ in range(count*4):
        b,src=rng.choice(pool)
        b=b.rotate(rng.randrange(360),expand=True,resample=Image.Resampling.BILINEAR)
        scale=rng.uniform(0.9,1.6)*size/(count**.5)/max(b.size)
        b=b.resize(tuple(round(v*scale) for v in b.size))
        x=rng.randrange(-b.width//4,size-b.width*3//4)
        y=rng.randrange(-b.height//4,size-b.height*3//4)
        mask=Image.new('L',im.size);mask.paste(b.getchannel('A'),(x,y))
        visible=np.asarray(mask)>127
        if visible.sum()<600:continue
        remaining=np.bincount(ids[~visible],minlength=len(areas)+1)[1:]
        if np.any(remaining<np.array(areas)*.4):continue
        sources.append(src);areas.append(int(visible.sum()))
        ids[visible]=len(sources);im.paste(b,(x,y),b)
        if len(sources)>=count:break
    lines=[]
    for j in range(len(sources)):
        x,y,w,h=cv2.boundingRect((ids==j+1).astype('uint8'))
        lines.append(f'1 {(x+w/2)/size} {(y+h/2)/size} {w/size} {h/size}')
    key=f'synthetic_{n}'
    im.save(dest/(key+'.jpg'),quality=92)
    (dest/(key+'.txt')).write_text('\n'.join(lines)+'\n')
    manifest[key]=sources
(dest/'manifest.json').write_text(json.dumps(manifest))
