import * as THREE from '../vendor/three.module.min.js'

// Each journal entry replaces one recorded 16³ chunk. Rebuild from the
// latest entry per location on scrubs, then apply only new chunks in order.
export function worldRecording(meta, blocks) {
  const { updates, camera } = meta
  const shape = meta.size.map(n => n*16)
  const [,width,height] = shape
  const current = new Uint8Array(shape[0]*width*height)
  const occupied = new Set()
  let cursor = 0
  function seek(tick) {
    let dirty = false
    if (cursor && updates[cursor-1][0] > tick) {
      current.fill(0)
      occupied.clear()
      cursor = 0
      dirty = true
    }
    while (cursor < updates.length && updates[cursor][0] <= tick) {
      const [,x,y,z] = updates[cursor]
      const base = 16*((x*width+y)*height+z)
      occupied.add(base)
      let offset = 4096 * cursor++
      for (let i=0; i<16; i++) for (let j=0; j<16; j++) {
        current.set(blocks.subarray(offset,offset+16),base+(i*width+j)*height)
        offset += 16
      }
      dirty = true
    }
    return dirty
  }
  // The camera follows map growth until the user takes control. No camera
  // interpolation changes the underlying trajectory or generates voxels.
  function pose(tick) {
    const [x,y,z,width,height,az,el] = camera[tick]
    const a = az*Math.PI/180, e = el*Math.PI/180
    const eye = [Math.cos(e)*Math.cos(a), Math.cos(e)*Math.sin(a), Math.sin(e)]
    const center = [x,y,z]
    const span = [width,height]
    return {center, eye, span}
  }
  const view = { ...pose(0), low:[0,0,0], size:height, shape }
  const route = routeFrames(meta.trajectory, meta.origin)
  return {steps:meta.frames-1, route, views:[view], recordings:[{current,seek}], occupied, pose}
}

// Camera positions are in east/north/up coordinates. The integer origin
// is a voxel centre, whereas the mesh begins at the lower face of cell 0.
function routeFrames(samples, origin) {
  const points = samples.map(([e,n,u]) =>
    new THREE.Vector3(e+origin[0]+.5, u+origin[2]+.5, -n-origin[1]-.5))
  let distance = 0, phase = 0
  return points.map((point,i) => {
    const previous = points[Math.max(i-1,0)]
    const speed = Math.hypot(point.x-previous.x, point.z-previous.z)
    distance += point.distanceTo(previous)
    phase += Math.min(speed * Math.PI / 1.15, Math.PI / 4)
    const stride = Math.sin(phase) * Math.min(.68, speed * 8)
    // Face the path tangent across turns. A fixed camera yaw is preserved
    // in the recording and used if there is no horizontal motion.
    const a = points[Math.max(0,i-8)], b = points[Math.min(points.length-1,i+8)]
    const yaw = a.x === b.x && a.z === b.z
      ? THREE.MathUtils.degToRad(samples[i][3])
      : Math.atan2(a.x-b.x, a.z-b.z)
    const middle = v => 16*Math.floor(v/16)+8
    const active = new THREE.Vector3(middle(point.x), middle(point.y), -middle(-point.z))
    return {point,yaw,stride,distance,active}
  })
}

function surveyor() {
  const avatar = new THREE.Group()
  const unit = new THREE.BoxGeometry()
  const colors = new Map()
  function box(parent, color, x,y,z, width,height,depth) {
    if (!colors.has(color)) colors.set(color, new THREE.MeshLambertMaterial({color}))
    const mesh = new THREE.Mesh(unit, colors.get(color))
    mesh.position.set(x,y,z)
    mesh.scale.set(width,height,depth)
    parent.add(mesh)
  }
  const navy = 0x102343, jacket = 0x135ef2, ice = 0xe9f6ff, cyan = 0x46fbff, orange = 0xff8518
  // A 1.80-block explorer with a cobalt field jacket, pale hood, LED eyes
  // and a contrasting pack so the silhouette reads from either direction.
  box(avatar, jacket, 0,.95,0, .52,.63,.35)
  box(avatar, navy, 0,.67,0, .52,.10,.36)
  box(avatar, cyan, 0,.97,-.18, .04,.52,.02)
  box(avatar, orange, 0,1.22,0, .59,.095,.45)
  box(avatar, navy, 0,.95,.22, .38,.48,.16)
  box(avatar, orange, 0,1,.31, .32,.28,.08)
  box(avatar, ice, 0,1.53,0, .61,.54,.55)
  box(avatar, navy, 0,1.52,-.259, .56,.30,.103)
  box(avatar, jacket, 0,1.52,.26, .37,.17,.05)
  const limbs = []
  for (const sign of [-1,1]) {
    box(avatar, cyan, sign*.126,1.53,-.32, .078,.125,.023)
    box(avatar, jacket, sign*.32,1.49,0, .065,.25,.22)
    const arm = new THREE.Group(), leg = new THREE.Group()
    arm.position.set(sign*.375,1.18,0)
    leg.position.set(sign*.138,.64,0)
    box(arm, jacket, 0,-.175,0, .224,.50,.30)
    box(arm, ice, 0,-.335,0, .226,.095,.306)
    box(arm, navy, 0,-.504,0, .20,.16,.23)
    box(leg, navy, 0,-.25,0, .24,.50,.285)
    box(leg, jacket, 0,-.52,-.04, .246,.14,.36)
    box(leg, navy, 0,-.61,-.04, .246,.06,.36)
    avatar.add(arm,leg)
    limbs.push({arm,leg,sign})
  }
  return {avatar,limbs}
}

// Camera-facing strip. True 3D positions and distances stay fixed when
// orbiting, while the feathered width stays constant in display pixels.
function ribbon() {
  const material = new THREE.ShaderMaterial({
    transparent:true, depthTest:false, depthWrite:false, side:THREE.DoubleSide,
    uniforms:{pixel:{value:1}, head:{value:0}},
    vertexShader:`
      attribute vec3 tangent3;
      attribute vec2 along;
      uniform float pixel;
      varying vec2 t;
      void main() {
        t=along;
        vec4 p=modelViewMatrix*vec4(position,1.);
        vec2 dir=(modelViewMatrix*vec4(tangent3,0.)).xy;
        p.xy+=vec2(-dir.y,dir.x)/max(length(dir),.00001)*along.x*pixel*5.;
        gl_Position=projectionMatrix*p;
      }`,
    fragmentShader:`
      uniform float head;
      varying vec2 t;
      void main() {
        float edge=abs(t.x);
        float age=clamp((head-t.y)/45.,0.,1.);
        float glow=1.-smoothstep(0.,1.,edge);
        float core=1.-smoothstep(.15,.32,edge);
        vec3 rim=vec3(.008,.24,1.);
        vec3 bright=mix(vec3(.13,1.,1.),vec3(.03,.47,1.),age);
        vec3 ink=mix(rim,bright,core);
        float opacity=(1.-age*.52)*min(1.,glow*glow*.8+core*.9);
        gl_FragColor=vec4(ink,opacity);
        #include <colorspace_fragment>
      }`
  })
  const mesh = new THREE.Mesh(new THREE.BufferGeometry(),material)
  mesh.frustumCulled = false
  mesh.renderOrder = 5
  function prepare(route) {
    const positions=[], directions=[], along=[], indices=[]
    route.forEach(({point, distance}, i) => {
      const dir = route[Math.min(i+1,route.length-1)].point.clone().sub(route[Math.max(i-1,0)].point)
      positions.push(...point,...point)
      directions.push(...dir,...dir)
      along.push(-1,distance,1,distance)
      const j = i*2
      if (i) indices.push(j-2,j-1,j, j,j-1,j+1)
    })
    mesh.geometry.dispose()
    const geometry = new THREE.BufferGeometry()
    geometry.setAttribute('position',new THREE.Float32BufferAttribute(positions,3))
    geometry.setAttribute('tangent3',new THREE.Float32BufferAttribute(directions,3))
    geometry.setAttribute('along',new THREE.Float32BufferAttribute(along,2))
    geometry.setIndex(indices)
    mesh.geometry = geometry
  }
  return {mesh,prepare}
}

export function observerOverlay() {
  const scene = new THREE.Scene()
  const {avatar,limbs} = surveyor()
  const sun = new THREE.DirectionalLight(0xfff9ef,2.1)
  sun.position.set(2,6,-3)
  scene.add(avatar, new THREE.HemisphereLight(0xffffff,0xc3dcff,2.2),sun)
  const activeWindow = new THREE.Group()
  const frame = new THREE.EdgesGeometry(new THREE.BoxGeometry(48,48,48))
  for (const visible of [false,true]) {
    const edges = new THREE.LineSegments(frame,new THREE.LineBasicMaterial({
      color:0x55eeff, transparent:true, depthWrite:false, depthTest:visible, opacity:visible ? .92 : .36
    }))
    edges.renderOrder = 3
    activeWindow.add(edges)
  }
  const trail = ribbon()
  const beacon = new THREE.Group()
  for (const [inner,outer,color,opacity] of [[0,.65,0x003382,.47],[.53,.64,0x43ffff,1],[.64,.8,0x27bbff,.27]]) {
    const ring = new THREE.Mesh(new THREE.RingGeometry(inner,outer,32),
      new THREE.MeshBasicMaterial({color,opacity,transparent:true,side:THREE.DoubleSide,depthWrite:false}))
    ring.rotation.x = -Math.PI/2
    ring.renderOrder = 6
    beacon.add(ring)
  }
  scene.add(trail.mesh,beacon)
  let current
  function seek(route,tick,grid) {
    if (current !== route) {
      current = route
      trail.prepare(route)
    }
    const {point,yaw,stride,distance,active} = route[tick]
    avatar.position.copy(point)
    avatar.rotation.y = yaw
    for (const {leg,arm,sign} of limbs) {
      leg.rotation.x = sign*stride
      arm.rotation.x = -sign*stride*.88
    }
    beacon.position.copy(point)
    activeWindow.position.copy(active)
    activeWindow.visible = grid
    trail.mesh.geometry.setDrawRange(0,tick*6)
    trail.mesh.material.uniforms.head.value = distance
  }
  function draw(renderer,camera,height) {
    if (!current) return
    const pixel = (camera.top-camera.bottom)/(camera.zoom*height)
    // At overview distance the observer is a readable map marker. Close-up
    // inspection recovers the model's actual size, anchored at the recorded foot.
    const scale = Math.max(1,pixel*15)
    avatar.scale.setScalar(scale)
    beacon.scale.setScalar(scale)
    trail.mesh.material.uniforms.pixel.value = pixel
    // Keep the locator legible even when the survey passes behind terrain.
    renderer.autoClear = false
    renderer.clearDepth()
    renderer.render(scene,camera)
    renderer.autoClear = true
  }
  return {seek,draw,window:activeWindow}
}
