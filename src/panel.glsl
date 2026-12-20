#version 330
// Camera-space rays pass through the tracked glass plane in panel coordinates.
// Positive Z points out of the appliance. X and Y increase right and down.
uniform sampler2D plate, separations;
uniform bool guide;
const vec3 paper=vec3(.79,.94,.985);
const vec3 copper=vec3(1.,.636,.288);
const vec3 navy=vec3(.04,.101,.143);
uniform mat3 toPanel, toGlass;
uniform float rake;
uniform vec3 eye;
uniform vec2 size, axis, pixelScale, origin;
uniform vec4 dial, power, start, display;
uniform vec2 keys[3];
uniform vec3 keySize;
out vec4 frag;

const float pi=3.141592654;
const vec3 amber=vec3(1.0,.658,.221);
const vec3 cool=vec3(.865,.969,1.);
const vec3 silver=vec3(1.,.982,.946);
float aa;
float sat(float x){return clamp(x,0.,1.);}
float cover(float sdf){return 1.-smoothstep(-aa,aa,sdf);}
float gauss(float x){return exp(-x*x);}
float box(vec2 p,vec2 h,float r){
    vec2 v=abs(p)-h+r;
    return length(max(v,0.))+min(0.,max(v.x,v.y))-r;
}
float seg(vec2 p,vec2 a,vec2 b){
    vec2 d=b-a;
    return length(p-a-d*sat(dot(p-a,d)/dot(d,d)));
}
float play(vec2 p){
    // triangles and parallel bars, etched directly into the cap
    p-=vec2(-4.,0.);
    return min(max(-p.x-6.,dot(vec2(p.x-8.,abs(p.y)),vec2(.55,.835))),
               box(vec2(abs(p.x-16.)-4.,p.y),vec2(1.9,8.75),.65));
}
float standby(vec2 p){
    return min(max(abs(length(p)-10.)-1.64,-max(abs(p.x)-4.,p.y)),
               seg(p,vec2(0.,-13.),vec2(0.,-2.))-1.64);
}
float thermo(vec2 p){
    vec2 q=p-vec2(-1.5,0.);
    float rim=abs(min(length(q-vec2(0,4))-3.4,seg(q,vec2(0.,-5.1),vec2(0.,3.))-2.2))-.77;
    float hashmark=box(vec2(p.x-5.5,abs(p.y+3.1)-2.1),vec2(1.9,.72),.35);
    return min(min(rim,hashmark),length(q-vec2(0,4))-1.55);
}
float spin(vec2 p){
    float r=length(p);
    float t=atan(p.y,p.x+.000001);
    float a=(t+pi)/(2.*pi);
    return min(abs(r-4.3*a-3.85),abs(r-4.3*a+.45))-.94;
}
float clockIcon(vec2 p){
    return min(abs(length(p)-7.15)-.84,min(seg(p,vec2(0),vec2(0.,-4.35)),seg(p,vec2(0),vec2(3.35,2.15)))-.82);
}
// Continuous studio lighting. Different sectors of the curved metal see
// the overhead scrim, dark room and narrow, high-contrast window.
float studio(vec3 v){
    // The light is fixed in the cabinet frame. Rotate out of the tilted face.
    float x=v.x,y=v.y*cos(rake)-v.z*sin(rake);
    float soft=.25+.62*smoothstep(-.6,.96,-y+.34*x);
    float strip=.47*gauss((x+.66-.15*y)*8.)+.45*gauss((y-.52+.11*x)*10.);
    float neg=.48*gauss((x-.40)*6.)+.25*gauss((y-.37)*8.);
    return clamp(soft+strip-neg,.075,1.22);
}
float brushed(vec2 v,vec3 V){
    float t=atan(v.y,v.x+.00001)+.49*V.x-.29*V.y;
    float r=length(v);
    float a=cos(2.*t+.89);
    float lobe=.13*a+.066*cos(t*4.-1.)+.081*sin(6.*t+1.8)+.026*cos(t*10.);
    float hair=.007*sin(9.1*r)+.006*sin(14.37*r)+.004*cos(19.3*r);
    return .722+smoothstep(0.,8.,r)*lobe+hair-.0021*v.y-.0009*v.x;
}
vec2 ellipse(vec2 p,float halfBar){return vec2(p.x-clamp(p.x,-halfBar,halfBar),p.y);}
float capsule(vec2 v,float halfBar,float r){return length(ellipse(v,halfBar))-r;}
float shell(vec3 p,float halfBar,float r,float h,float bevel){
    vec2 d=vec2(capsule(p.xy,halfBar,r),abs(p.z-h*.5)-h*.5)+bevel;
    return length(max(d,0.))+min(0.,max(d.x,d.y))-bevel;
}
// One solid per physical switch. kind 0 = knob, 1 = power,
// 2 = play, 3..5 = temperature, spin, delay.
vec3 hardware(vec3 base, vec2 p, vec4 part, float halfBar, int kind, float room){
    vec2 q=p-part.xy;
    float r=part.z,h=part.w;
    bool knob=kind==0, run=kind==2, small=kind>=3;
    float rim=knob?6.6:(small?2.:4.);
    float clearance=capsule(q,halfBar,r);
    if(clearance>h*1.46+12.)return base;
    vec3 view=normalize(eye-vec3(p,0));
    vec2 slope=view.xy/view.z;
    float c=cos(rake),s=sin(rake);
    vec2 lightSlope=vec2(.32,.57*c-s)/(c+.57*s);
    float shadowD=capsule(q-h*lightSlope,halfBar,r);
    // Broad penumbra and tight contact, in panel units.
    base*=1.-.54*(1.-smoothstep(-h*.17,h*.67,shadowD));
    base*=1.-.68*exp(-max(0.,clearance-rim)*1.9/(h*.31+3.));
    vec3 dark=vec3(.047,.051,.055);
    vec2 U=normalize(ellipse(q,halfBar)+vec2(.0001,0.));
    float wrap=dot(U,vec2(-.43,-.903));
    float lip=studio(reflect(-view,normalize(vec3(U,.84))));
    // Recessed socket with black rubber well and perimeter trim.
    float edge=clearance-rim;
    base=mix(base,dark,cover(edge));
    base=mix(base,silver*(.10+.67*lip),cover(abs(edge+1.)-(small?.35:.72)));
    base=mix(base,vec3(.03,.034,.039)+.065*max(0.,-wrap),cover(edge+1.6));
    if(run){
        base+=amber*.24*gauss((edge+2.65)*.42);
        base=mix(base,amber*1.1,cover(abs(edge+2.65)-.91));
    }
    if(knob){
        float phase=atan(q.y,q.x+.00001)*60.;
        float dash=smoothstep(.78,.96,cos(phase))*cover(abs(clearance-3.8)-1.0);
        base=mix(base,silver*.57,dash);
    }
    if(guide){
        base=mix(base,navy,cover(clearance-rim));
        base=mix(base,paper,cover(abs(clearance-rim)-.5));
        base=mix(base,copper,cover(abs(clearance-1.75)-.38));
        base=mix(base,vec3(.27,.55,.67),cover(abs(clearance)-.42));
    }
    // Trace to the first hit on a capped and rounded solid.
    float bevel=knob?2.6:(small?1.55:2.35);
    float z=h;
    if(capsule(q+h*slope,halfBar,r)>h*length(slope)+aa) return base;
    vec3 hit=vec3(q+h*slope,h);
    float d=0.;
    for(int j=0;j<24;j++){
        hit=vec3(q+z*slope,z);
        d=shell(hit,halfBar,r,h,bevel);
        if(d<.012 || z<0.)break;
        z-=d*view.z;
    }
    if(z<0. || d>.12)return base;
    vec2 local=hit.xy;
    vec2 side=ellipse(local,halfBar);
    float dist=length(side);
    float radial=dist-r;
    float nz=sat((hit.z-h+bevel)/bevel);
    vec3 n=normalize(vec3(normalize(side+vec2(1.e-6,0))*max(.000001,radial+bevel),max(0.,hit.z-h+bevel)));
    float light=studio(reflect(-view,n));
    vec3 col=silver*(.08+.89*light);
    float t=atan(side.y,side.x+.00001);
    // Fine straight fluting in the aluminum skirt. Band-limit at glancing angles.
    if(knob && nz<.03){
        float rib=sin(138.*t)*smoothstep(.12,.72,dot(view,n));
        col*=.76+.145*rib+.042*cos(276.*t);
        col*=1.-.60*cover(abs(z-3.9)-.9);
        col*=.7+.30*smoothstep(0.,8.,z);
    }
    if(small && nz<.04)col*=.44;
    if(nz>.994){
        if(knob){
            float l=brushed(local,view);
            l*=1.-.34*gauss((radial+4.)*1.9);
            l+=.165*gauss((radial+4.85)*2.9);
            col=silver*l;
            float mark=seg(local,axis*(r-16.),axis*(r-6.8));
            col=mix(col,vec3(.079,.064,.036),cover(mark-2.06));
            col=mix(col,amber*1.06,cover(mark-1.14));
        } else if(small){
            vec3 cap=vec3(.169,.179,.184)+.065*(-local.y/r)+.058*view.x+.029*room;
            cap+=.055*gauss((radial+2.25)*2.);
            col=mix(col,cap,cover(radial+1.84));
            float pict=kind==3?thermo(local):kind==4?spin(local):clockIcon(local);
            col=mix(col,silver*.948,cover(pict));
        } else {
            float pict=run?play(local):standby(local);
            col=silver*(.36+.59*brushed(local,view));
            col=mix(col,vec3(.097,.101,.105),cover(pict));
        }
    }
    if(guide){
        float radius=radial+r;
        float crosshair=cover(min(abs(local.x),abs(local.y))-.21);
        float profile=cover(abs(radial+bevel)-.4);
        float v=abs(fract(t*(knob?36.:12.)/pi)-.5);
        float idxLine=cover(v*radius*(knob?.087266:.261799)-.29);
        vec3 wire=mix(navy,vec3(.17,.37,.41),.58*crosshair);
        if(nz<.995){
            float lat=cover(abs(fract(z/(knob?4.:2.))-.5)*(knob?4.:2.)-.25);
            float u=halfBar>0.&&abs(local.x)<halfBar ? cover(abs(fract(local.x/5.)-.5)*5.-.24) : idxLine;
            wire=mix(navy,vec3(.31,.57,.70),max(lat,u));
        }else{
            if(knob){
                float etch=cover(abs(radial+5.)-.36);
                float ring=cover(abs(radial+12.)-.31);
                float ticks=idxLine*cover(abs(radial+8.55)-3.35);
                wire=mix(wire,vec3(.46,.73,.825),max(max(etch,ring),ticks));
                wire=mix(wire,copper,cover(seg(local,axis*(r-16.),axis*(r-6.8))-1.56));
                wire=mix(wire,paper,cover(abs(radius-3.6)-.42));
            }else{
                float icon=kind==1?standby(local):kind==2?play(local):kind==3?thermo(local):kind==4?spin(local):clockIcon(local);
                wire=mix(wire,paper,cover(icon));
            }
        }
        wire=mix(wire,paper,max(profile,cover(abs(radial)-.38)*smoothstep(.03,.15,nz)));
        return wire;
    }
    return col*(.95+.09*room);
}
void main(){
    vec2 pixel=origin+gl_FragCoord.xy*pixelScale-.5;
    vec2 res=vec2(textureSize(plate,0));
    vec3 src=texture(plate,(pixel+.5)/res).rgb;
    vec3 h=toPanel*vec3(pixel,1.);
    vec2 p=h.xy/h.z;
    vec2 dx=dFdx(p),dy=dFdy(p);
    aa=.59*max(length(dx),length(dy));
    vec3 g=toGlass*vec3(pixel,1.);
    float border=box(g.xy/g.z-size*.5,size*.5,15.);
    if(border>=0.){frag=vec4(src,1.);return;}
    vec2 uv=p/size;
    vec3 ink=textureGrad(separations,uv,dx/size,dy/size).rgb;
    float room=dot(src,vec3(.22,.69,.09));
    // Give the existing glass neutral density while retaining the moving windows.
    vec3 col=src*vec3(.675,.695,.724)+vec3(.002,.009,.015);
    col=mix(src,col,smoothstep(0.,3.,-border));
    vec2 span=display.zw*.5;
    float window=box(p-display.xy-span,span,6.5);
    col*=1.-.33*cover(window-1.);
    col=mix(col,vec3(.023,.03,.038)+src*.24,cover(window));
    col+=cover(abs(window)-.51)*mix(.058,.16,smoothstep(-10.,30.,p.y-display.y-span.y));
    float litInk=ink.g;
    float inDisplay=cover(window);
    vec3 emission=mix(amber,cool,inDisplay);
    col=mix(col,mix(vec3(.78,.80,.81),silver,room*.67+.32),ink.r);
    col=mix(col,mix(vec3(.59,.611,.624),col+.034,inDisplay),ink.b*.91);
    if(abs(window)<50. || length(p-dial.xy)<105.){
        float fog=0.;
        for(int k=0;k<8;k++){
            float t=float(k)*2.39996;
            vec2 d=(vec2(sin(t),cos(t))*(1.+float(k)*.36));
            fog+=textureGrad(separations,uv+d/size,dx/size,dy/size).g;
        }
        col+=emission*(fog*.024);
    }
    col=mix(col,emission*1.17,litInk);
    if(guide){
        vec2 grid=abs(fract((p-dial.xy)/20.+.5)-.5)*20.;
        float tick=cover(min(grid.x,grid.y)-.17);
        col=navy+src*.115+tick*vec3(.036,.082,.106);
        col=mix(col,vec3(.27,.5,.60),cover(abs(border+6.)-.25));
        col=mix(col,vec3(.35,.65,.70),cover(abs(window)-.42));
        col=mix(col,paper,.86*ink.r);
        col=mix(col,copper,ink.g);
        col=mix(col,paper,ink.b*mix(.68,.13,inDisplay));
    }
    col=hardware(col,p,dial,0.,0,room);
    col=hardware(col,p,power,0.,1,room);
    col=hardware(col,p,start,0.,2,room);
    for(int i=0;i<3;i++)
        col=hardware(col,p,vec4(keys[i],keySize.y*.5,keySize.z), (keySize.x-keySize.y)*.5,3+i,room);
    frag=vec4(col,1.);
}
