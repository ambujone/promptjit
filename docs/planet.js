// Draws Claude Opus as a planet and the tiny AI as a small sun. To scale by volume: 5e12 / 596e6 = 8,389 and its cube root is 20.3, so the radius of the sun is the planet's by 20.3.
// paint(canvas, {w, h, planet: [x, y, r], sun: [x, y], spin}) in pixels from the top left
const FRAG = `precision highp float; uniform vec2 size; uniform vec3 P; uniform vec3 S; uniform float spin;
float hash(vec3 p){p=fract(p*vec3(.1031,.1030,.0973));p+=dot(p,p.yxz+33.33);return fract((p.x+p.y)*p.z);}
float noise(vec3 x){vec3 i=floor(x),f=fract(x);f=f*f*(3.-2.*f);return mix(mix(mix(hash(i),hash(i+vec3(1,0,0)),f.x),mix(hash(i+vec3(0,1,0)),hash(i+vec3(1,1,0)),f.x),f.y),mix(mix(hash(i+vec3(0,0,1)),hash(i+vec3(1,0,1)),f.x),mix(hash(i+vec3(0,1,1)),hash(i+vec3(1,1,1)),f.x),f.y),f.z);}
float fbm(vec3 p){float a=.5,s=0.;for(int i=0;i<7;i++){s+=a*noise(p);p=p*2.03+vec3(7.1,3.7,1.3);a*=.5;}return s;}
void main(){
  vec2 q=vec2(gl_FragCoord.x,size.y-gl_FragCoord.y); vec3 c=vec3(.010,.014,.030);
  vec2 g=floor(q/3.); float st=hash(vec3(g,7.)); if(st>.9972){vec2 d=fract(q/3.)-.5;c+=vec3(.75,.85,1.)*pow((st-.9972)/.0028,3.)*exp(-dot(d,d)*9.);}
  vec2 d=(q-P.xy)/P.z; float r=length(d);
  vec2 sd=q-S.xy; float sr=length(sd)/S.z;
  vec3 L=normalize(vec3((S.xy-P.xy)/P.z,.62)); 
  if(r<1.){
    vec3 n=vec3(d,sqrt(1.-r*r)); float a=.32; vec3 m=vec3(n.x*cos(a)-n.y*sin(a),n.x*sin(a)+n.y*cos(a),n.z); m.xz=mat2(cos(spin),-sin(spin),sin(spin),cos(spin))*m.xz;
    float w=fbm(m*vec3(2.2,5.,2.2)+4.); float w2=fbm(m*vec3(5.,16.,5.)+w*3.2);
    float b=sin(m.y*17.+w*5.5+w2*2.2)*.5+.5;
    vec3 k=mix(vec3(.035,.13,.40),vec3(.10,.36,.82),b); k=mix(k,vec3(.55,.78,1.),smoothstep(.56,.80,w2)*.62); k*=.78+.5*fbm(m*vec3(16.,50.,16.)+w2*4.);
    float l=max(0.,dot(n,normalize(vec3(L.x,L.y,.75)))); float dist=length(q-S.xy)/P.z;
    vec3 lit=k*(.10+1.15*pow(l,1.25)); lit+=vec3(1.,.50,.18)*exp(-dist*5.2)*.95*(.35+b*.65);
    float rim=pow(1.-n.z,3.2); lit+=vec3(.30,.62,1.)*rim*(.25+1.1*l); lit+=vec3(1.,.62,.30)*pow(1.-n.z,2.2)*exp(-dist*5.5)*1.6; c=lit;
  } else { float h=(r-1.); float f=max(0.,dot(normalize(d),normalize(S.xy-P.xy))); c+=vec3(.22,.52,1.)*exp(-h*26.)*(.22+.75*pow(f,3.)); c+=vec3(.16,.34,.9)*exp(-h*7.)*.16*f; c+=vec3(1.,.50,.20)*exp(-h*34.)*exp(-length(q-S.xy)/P.z*6.)*1.4; }
  float glow=exp(-max(sr-1.,0.)*1.5)*1.25+.26/(1.+max(sr-1.,0.)*max(sr-1.,0.)*.35);
  if(sr>=1.) c+=vec3(1.,.42,.12)*glow;
  float ray=pow(max(0.,1.-abs(sd.y)/(S.z*.20)),2.)*exp(-abs(sd.x)/(S.z*5.)); c+=vec3(1.,.55,.25)*ray*.5;
  if(sr<1.015){float z=sqrt(max(0.,1.-sr*sr)); vec3 n=vec3(sd/S.z,z); float f=fbm(n*4.5+2.); f=fbm(n*6.+f*3.); vec3 s=mix(vec3(2.1,.95,.32),vec3(2.6,1.75,.85),clamp(pow(z,.8)*.85+(f-.5)*.9,0.,1.)); c=mix(c,s*1.25,smoothstep(1.012,.985,sr));}
  c=1.-exp(-c*1.25); c+= (hash(vec3(q,1.))-.5)/190.; gl_FragColor=vec4(c,1.);
}`;
const RATIO = Math.cbrt(5e12 / 596e6);
function paint(canvas, { w, h, planet, sun, spin = 0, scale = devicePixelRatio }) {
  canvas.width = w * scale; canvas.height = h * scale; canvas.style.cssText += `;width:${w}px;height:${h}px`;
  const gl = canvas.gl ??= canvas.getContext("webgl", { preserveDrawingBuffer: true, antialias: false });
  if (!canvas.prog) { const p = gl.createProgram(); for (const [t, s] of [[gl.VERTEX_SHADER, "attribute vec2 p;void main(){gl_Position=vec4(p,0,1);}"], [gl.FRAGMENT_SHADER, FRAG]]) { const x = gl.createShader(t); gl.shaderSource(x, s); gl.compileShader(x); if (!gl.getShaderParameter(x, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(x)); gl.attachShader(p, x); }
    gl.linkProgram(p); gl.useProgram(p); gl.bindBuffer(gl.ARRAY_BUFFER, gl.createBuffer()); gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 3, -1, -1, 3]), gl.STATIC_DRAW); gl.enableVertexAttribArray(0); gl.bindAttribLocation(p, 0, "p"); gl.vertexAttribPointer(gl.getAttribLocation(p, "p"), 2, gl.FLOAT, false, 0, 0); canvas.prog = p; }
  const u = (n) => gl.getUniformLocation(canvas.prog, n), s = scale; gl.viewport(0, 0, canvas.width, canvas.height);
  gl.uniform2f(u("size"), w * s, h * s); gl.uniform3f(u("P"), planet[0] * s, planet[1] * s, planet[2] * s); gl.uniform3f(u("S"), sun[0] * s, sun[1] * s, planet[2] / RATIO * s); gl.uniform1f(u("spin"), spin); gl.drawArrays(gl.TRIANGLES, 0, 3);
}
