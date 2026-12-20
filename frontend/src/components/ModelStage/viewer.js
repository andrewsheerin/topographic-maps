/* The 3D viewer: an imperative three.js scene showing the generated parts on
   a print bed with millimetre rulers and a FRONT marker. z is up, x east, y
   north, exactly the exported coordinates. Colouring is live: every part
   uses one shader whose uniforms hold its colour, or for the terrain top up
   to 16 elevation bands chosen per grid cell (the same rule the 3MF export
   uses, so what you see is what prints). */

import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';

import { HEX_RE, sortedBands } from '../../lib/colors.js';

const MAX_BANDS = 16;

const VERTEX = /* glsl */ `
  uniform float uCutoffs[${MAX_BANDS - 1}];
  uniform int uNBands;
  in float cellMean;
  flat out int vBand;
  out vec3 vWorld;
  void main() {
    int b = 0;
    for (int i = 0; i < ${MAX_BANDS - 1}; i++) {
      if (i < uNBands - 1 && cellMean >= uCutoffs[i]) b++;
    }
    vBand = b;
    vec4 w = modelMatrix * vec4(position, 1.0);
    vWorld = w.xyz;
    gl_Position = projectionMatrix * viewMatrix * w;
  }
`;

const FRAGMENT = /* glsl */ `
  uniform vec3 uColors[${MAX_BANDS}];
  uniform vec3 uLightDir;
  uniform float uAmbient;
  flat in int vBand;
  in vec3 vWorld;
  out vec4 fragColor;
  void main() {
    vec3 n = normalize(cross(dFdx(vWorld), dFdy(vWorld)));
    if (dot(n, cameraPosition - vWorld) < 0.0) n = -n;
    vec3 l = normalize(uLightDir);
    float diff = max(dot(n, l), 0.0);
    float fill = max(dot(n, normalize(vec3(-l.x, -l.y, 0.5))), 0.0) * 0.22;
    vec3 c = uColors[vBand];
    fragColor = vec4(c * (uAmbient + (1.0 - uAmbient) * min(diff + fill, 1.0)), 1.0);
  }
`;

// sRGB hex -> components in [0, 1], no colour management: the shader writes
// the chosen colour to an sRGB canvas as-is, so a swatch and the model match.
function rgb(hex, fallback = '#888888') {
  const h = HEX_RE.test(hex || '') ? hex : fallback;
  return new THREE.Vector3(
    parseInt(h.slice(1, 3), 16) / 255,
    parseInt(h.slice(3, 5), 16) / 255,
    parseInt(h.slice(5, 7), 16) / 255,
  );
}

function makeMaterial() {
  return new THREE.ShaderMaterial({
    glslVersion: THREE.GLSL3,
    vertexShader: VERTEX,
    fragmentShader: FRAGMENT,
    uniforms: {
      uColors: { value: Array.from({ length: MAX_BANDS }, () => new THREE.Vector3(0.5, 0.5, 0.5)) },
      uCutoffs: { value: new Array(MAX_BANDS - 1).fill(0) },
      uNBands: { value: 1 },
      uLightDir: { value: new THREE.Vector3(0.45, -0.35, 1.0) },
      uAmbient: { value: 0.58 },
    },
  });
}

function setSolid(material, hex) {
  material.uniforms.uNBands.value = 1;
  material.uniforms.uColors.value[0].copy(rgb(hex));
}

function setBands(material, bands) {
  const sorted = sortedBands(bands).slice(0, MAX_BANDS);
  material.uniforms.uNBands.value = sorted.length;
  sorted.forEach((b, i) => {
    material.uniforms.uColors.value[i].copy(rgb(b.color));
    if (i < sorted.length - 1) material.uniforms.uCutoffs.value[i] = Number(b.upto);
  });
}

function cssColor(name) {
  return getComputedStyle(document.documentElement).getPropertyValue(name).trim();
}

function textSprite(text, color, heightMm, font = '600 48px "Space Grotesk", system-ui, sans-serif') {
  const canvas = document.createElement('canvas');
  const ctx = canvas.getContext('2d');
  ctx.font = font;
  const w = Math.ceil(ctx.measureText(text).width) + 16;
  canvas.width = w;
  canvas.height = 64;
  ctx.font = font;
  ctx.fillStyle = color;
  ctx.textBaseline = 'middle';
  ctx.fillText(text, 8, 32);
  const texture = new THREE.CanvasTexture(canvas);
  texture.colorSpace = THREE.SRGBColorSpace;
  const sprite = new THREE.Sprite(
    new THREE.SpriteMaterial({ map: texture, transparent: true, depthTest: false }),
  );
  sprite.scale.set((heightMm * w) / 64, heightMm, 1);
  return sprite;
}

export class Viewer {
  constructor(container) {
    this.container = container;
    this.renderer = new THREE.WebGLRenderer({ antialias: true, alpha: false });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    this.renderer.outputColorSpace = THREE.SRGBColorSpace;
    container.appendChild(this.renderer.domElement);

    this.scene = new THREE.Scene();
    this.camera = new THREE.PerspectiveCamera(38, 1, 1, 5000);
    this.camera.up.set(0, 0, 1);
    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.08;
    this.controls.maxPolarAngle = Math.PI / 2 - 0.03;
    this.controls.screenSpacePanning = false;

    this.bedGroup = new THREE.Group();
    this.modelGroup = new THREE.Group();
    this.scene.add(this.bedGroup, this.modelGroup);
    this.parts = new Map(); // key -> { mesh, materials: [...] }
    this.bedMm = 256;
    this.modelSize = null;

    this.resize = this.resize.bind(this);
    this.observer = new ResizeObserver(this.resize);
    this.observer.observe(container);
    this.resize();
    this.applyTheme();
    this.buildBed();
    this.resetView();

    // Render on demand: a frame is drawn only when the camera moved (the
    // damped controls report that) or something in the scene changed.
    this.running = true;
    this.dirty = true;
    const tick = () => {
      if (!this.running) return;
      const moved = this.controls.update();
      if (moved || this.dirty) {
        this.dirty = false;
        this.renderer.render(this.scene, this.camera);
      }
      this.raf = requestAnimationFrame(tick);
    };
    tick();
  }

  invalidate() {
    this.dirty = true;
  }

  resize() {
    const w = this.container.clientWidth || 1;
    const h = this.container.clientHeight || 1;
    this.renderer.setSize(w, h, false);
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
    this.invalidate();
  }

  applyTheme() {
    this.scene.background = new THREE.Color(cssColor('--color-stage-bg'));
    this.buildBed();
    this.invalidate();
  }

  setBed(mm) {
    this.bedMm = mm;
    this.buildBed();
    this.placeModel();
    this.invalidate();
  }

  buildBed() {
    const g = this.bedGroup;
    while (g.children.length) {
      const c = g.children.pop();
      c.geometry?.dispose();
      c.material?.map?.dispose();
      c.material?.dispose();
    }
    const B = this.bedMm;
    const bed = new THREE.Mesh(
      new THREE.PlaneGeometry(B, B),
      new THREE.MeshBasicMaterial({ color: new THREE.Color(cssColor('--color-bed')) }),
    );
    bed.position.set(B / 2, B / 2, -0.05);
    g.add(bed);

    const minor = [];
    const major = [];
    for (let v = 0; v <= B; v += 10) {
      const arr = v % 50 === 0 ? major : minor;
      arr.push(v, 0, 0, v, B, 0, 0, v, 0, B, v, 0);
    }
    const lineGeo = (arr) =>
      new THREE.BufferGeometry().setAttribute('position', new THREE.Float32BufferAttribute(arr, 3));
    const gridColor = new THREE.Color(cssColor('--color-bed-grid'));
    const lineColor = new THREE.Color(cssColor('--color-bed-line'));
    g.add(new THREE.LineSegments(lineGeo(minor), new THREE.LineBasicMaterial({ color: gridColor })));
    g.add(
      new THREE.LineSegments(
        lineGeo(major),
        new THREE.LineBasicMaterial({ color: gridColor, transparent: true, opacity: 0.9 }),
      ),
    );

    // Rulers along the front (south) and left (west) edges, ticks every 10 mm,
    // labels every 50 mm.
    const ticks = [];
    for (let v = 0; v <= B; v += 10) {
      const len = v % 50 === 0 ? 6 : 3;
      ticks.push(v, -2, 0, v, -2 - len, 0);
      ticks.push(-2, v, 0, -2 - len, v, 0);
    }
    ticks.push(0, -2, 0, B, -2, 0, -2, 0, 0, -2, B, 0);
    g.add(new THREE.LineSegments(lineGeo(ticks), new THREE.LineBasicMaterial({ color: lineColor })));
    const labelColor = cssColor('--color-bed-line');
    for (let v = 0; v <= B; v += 50) {
      const sx = textSprite(String(v), labelColor, 6);
      sx.position.set(v, -13, 0);
      g.add(sx);
      const sy = textSprite(String(v), labelColor, 6);
      sy.position.set(-16, v, 0);
      g.add(sy);
    }
    const unit = textSprite('mm', labelColor, 5);
    unit.position.set(B + 10, -13, 0);
    g.add(unit);

    const front = textSprite('FRONT', labelColor, 8, '700 48px "Space Grotesk", system-ui, sans-serif');
    front.position.set(B / 2, -26, 0);
    g.add(front);
    const tri = new THREE.Mesh(
      new THREE.BufferGeometry().setAttribute(
        'position',
        new THREE.Float32BufferAttribute([B / 2 - 4, -21, 0, B / 2 + 4, -21, 0, B / 2, -16, 0], 3),
      ),
      new THREE.MeshBasicMaterial({ color: lineColor, side: THREE.DoubleSide }),
    );
    g.add(tri);
  }

  resetView() {
    const B = this.bedMm;
    const target = new THREE.Vector3(B / 2, B / 2, 0);
    // Frame the model (with the bed as context), or the whole bed when empty.
    const span = this.modelSize
      ? Math.max(this.modelSize[0], this.modelSize[1], B * 0.55) * 1.7
      : B * 1.3;
    const d = span / 2 / Math.tan((this.camera.fov * Math.PI) / 360);
    const dir = new THREE.Vector3(-0.42, -1.0, 0.78).normalize();
    this.camera.position.copy(target).addScaledVector(dir, d);
    this.camera.near = Math.max(0.5, d / 100);
    this.camera.far = d * 10;
    this.camera.updateProjectionMatrix();
    this.controls.target.copy(target);
    this.controls.minDistance = d * 0.15;
    this.controls.maxDistance = d * 4;
    this.controls.update();
    this.invalidate();
  }

  clearModel() {
    for (const { mesh, materials } of this.parts.values()) {
      this.modelGroup.remove(mesh);
      mesh.geometry.dispose();
      materials.forEach((m) => m.dispose());
    }
    this.parts.clear();
    this.modelSize = null;
  }

  /** Load a parsed payload (lib/meshPayload.js). */
  setModel(parsed) {
    this.clearModel();
    if (!parsed) return;
    for (const p of parsed.parts) {
      const geometry = new THREE.BufferGeometry();
      geometry.setAttribute('position', new THREE.BufferAttribute(p.positions, 3));
      geometry.setAttribute(
        'cellMean',
        new THREE.BufferAttribute(p.cellMean || new Float32Array(p.nVertices), 1),
      );
      geometry.setIndex(new THREE.BufferAttribute(p.indices, 1));
      const materials = [makeMaterial()];
      if (p.key === 'terrain') {
        materials.push(makeMaterial());
        geometry.addGroup(0, p.nTopFaces * 3, 0);
        geometry.addGroup(p.nTopFaces * 3, (p.nFaces - p.nTopFaces) * 3, 1);
      } else {
        geometry.addGroup(0, p.nFaces * 3, 0);
      }
      const mesh = new THREE.Mesh(geometry, materials);
      mesh.renderOrder = p.key === 'terrain' ? 0 : 1;
      this.modelGroup.add(mesh);
      this.parts.set(p.key, { mesh, materials });
    }
    this.modelSize = parsed.meta.size_mm;
    this.placeModel();
    this.resetView();
  }

  placeModel() {
    if (!this.modelSize) return;
    const [sx, sy] = this.modelSize;
    this.modelGroup.position.set((this.bedMm - sx) / 2, (this.bedMm - sy) / 2, 0);
  }

  /** Live colouring: { mode, parts: {key: hex}, bands: [{upto, color}], visible: {key: bool} }. */
  setStyle(style) {
    for (const [key, { mesh, materials }] of this.parts) {
      mesh.visible = style.visible?.[key] !== false;
      if (key === 'terrain') {
        const banded = style.mode === 'elevation' && style.bands?.length > 0;
        if (banded) {
          setBands(materials[0], style.bands);
          setSolid(materials[1], sortedBands(style.bands)[0].color);
        } else {
          setSolid(materials[0], style.parts.terrain);
          setSolid(materials[1], style.parts.terrain);
        }
      } else {
        setSolid(materials[0], style.parts[key]);
      }
    }
    this.invalidate();
  }

  dispose() {
    this.running = false;
    cancelAnimationFrame(this.raf);
    this.observer.disconnect();
    this.controls.dispose();
    this.clearModel();
    this.renderer.dispose();
    this.renderer.domElement.remove();
  }
}
