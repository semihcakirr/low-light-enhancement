/* Classical CSE464 enhancement algorithms using OpenCV.js. */
(function(root){
const names=['Original','Gamma Correction','Histogram Equalization','CLAHE','Retinex','Gamma + HE (Hybrid)'];
const roundEven=x=>{const i=Math.floor(x),f=x-i;return f===.5?i+(i%2):Math.round(x)};
const percentile=(a,p)=>{const n=(a.length-1)*p,i=Math.floor(n);return a[i]+(a[Math.min(i+1,a.length-1)]-a[i])*(n-i)};
function processRGB(cv, pixels, w,h,p){
  let mats=[];const keep=m=>{mats.push(m);return m},n=w*h, out=[new Uint8Array(pixels)];
  try{
    const src=keep(new cv.Mat(h,w,cv.CV_8UC3));src.data.set(pixels);
    const hsv=keep(new cv.Mat());cv.cvtColor(src,hsv,cv.COLOR_RGB2HSV);
    const v=keep(new cv.Mat(h,w,cv.CV_8UC1));for(let i=0;i<n;i++)v.data[i]=hsv.data[3*i+2];
    const gamma=keep(new cv.Mat(h,w,cv.CV_8UC1)),he=keep(new cv.Mat()),clahe=keep(new cv.Mat()),ret=keep(new cv.Mat(h,w,cv.CV_8UC1));
    const lut=Uint8Array.from({length:256},(_,i)=>roundEven(255*(i/255)**p.gamma));
    for(let i=0;i<n;i++)gamma.data[i]=lut[v.data[i]];
    cv.equalizeHist(v,he);
    const cla=new cv.CLAHE(p.clip,new cv.Size(p.tiles,p.tiles));
    try{cla.apply(v,clahe)}finally{cla.delete()}
    const vf=keep(new cv.Mat()),blur=keep(new cv.Mat());v.convertTo(vf,cv.CV_32F);
    cv.GaussianBlur(vf,blur,new cv.Size(0,0),p.sigma,p.sigma,cv.BORDER_REFLECT_101);
    const ref=new Float32Array(n);for(let i=0;i<n;i++)ref[i]=Math.fround(Math.log1p(vf.data32F[i]))-Math.fround(Math.log1p(blur.data32F[i]));
    const sorted=ref.slice().sort(),lo=percentile(sorted,.01),hi=percentile(sorted,.99);
    for(let i=0;i<n;i++)ret.data[i]=hi-lo>1e-6?roundEven(Math.min(1,Math.max(0,(ref[i]-lo)/(hi-lo)))*255):v.data[i];
    const converted=keep(hsv.clone()),rgb=keep(new cv.Mat());
    for(const channel of [gamma,he,clahe,ret]){
      for(let i=0;i<n;i++)converted.data[3*i+2]=channel.data[i];
      cv.cvtColor(converted,rgb,cv.COLOR_HSV2RGB);out.push(new Uint8Array(rgb.data));
    }
    const fused=Uint8Array.from(out[1],(x,i)=>roundEven(Math.fround(Math.fround(p.alpha*x)+Math.fround((1-p.alpha)*out[2][i]))));out.push(fused);
    return out;
  }finally{for(const m of mats.reverse())m.delete()}
}
function measure(a,b,w,h){
 if(a.length!==b.length)throw Error('Image dimensions must match.');
 let mse=0;for(let i=0;i<a.length;i++)mse+=(a[i]-b[i])**2;mse/=a.length;
 const win=Math.min(7,w,h)-((Math.min(7,w,h)%2===0)?1:0);
 if(win<3)throw Error('SSIM needs images at least 3 × 3.');
 const n=win*win,norm=n/(n-1),stride=w+1,len=stride*(h+1),C1=6.5025,C2=58.5225;
 let s=0;
 const sums=Array.from({length:5},()=>new Float64Array(len));
 for(let c=0;c<3;c++){
   for(const m of sums)m.fill(0);
   for(let y=1;y<=h;y++){
     let sa=0,sb=0,saa=0,sbb=0,sab=0;
     for(let x=1;x<=w;x++){
       const i=3*((y-1)*w+x-1)+c,u=a[i],v=b[i],j=y*stride+x,k=j-stride;
       sa+=u;sb+=v;saa+=u*u;sbb+=v*v;sab+=u*v;
       sums[0][j]=sums[0][k]+sa;sums[1][j]=sums[1][k]+sb;sums[2][j]=sums[2][k]+saa;sums[3][j]=sums[3][k]+sbb;sums[4][j]=sums[4][k]+sab;
     }
   }
   for(let y=win;y<=h;y++)for(let x=win;x<=w;x++){
     const d=y*stride+x,b=d-win,a=d-win*stride,e=a-win;
     const t0=(sums[0][d]-sums[0][b]-sums[0][a]+sums[0][e])/n;
     const t1=(sums[1][d]-sums[1][b]-sums[1][a]+sums[1][e])/n;
     const t2=((sums[2][d]-sums[2][b]-sums[2][a]+sums[2][e])/n-t0*t0)*norm;
     const t3=((sums[3][d]-sums[3][b]-sums[3][a]+sums[3][e])/n-t1*t1)*norm;
     const t4=((sums[4][d]-sums[4][b]-sums[4][a]+sums[4][e])/n-t0*t1)*norm;
     s+=((2*t0*t1+C1)*(2*t4+C2))/((t0*t0+t1*t1+C1)*(t2+t3+C2));
   }
 }
 return {psnr:mse===0?'∞':10*Math.log10(255*255/mse),ssim:s/(3*(w-win+1)*(h-win+1))};
}
const api={processRGB,measure,names};if(typeof module!=='undefined')module.exports=api;else root.LowLight=api;
})(globalThis);
