const fs = require('fs');
const path = require('path');

let dash = fs.readFileSync('dashboard.html', 'utf8');
let live = fs.readFileSync('live-detection.html', 'utf8');

// 1. Fix the React import error in Babel standalone
dash = dash.replace(
  'import { useState, useEffect, useRef, useCallback } from "react";',
  'const { useState, useEffect, useRef, useCallback } = React;'
);

// 2. Fix the "export default" error in Babel standalone script
dash = dash.replace('export default function App()', 'function App()');

// 3. Prepare the live detection HTML as a template string
// We MUST escape </script> otherwise the browser's HTML parser closes the parent script tag prematurely!
const liveEscaped = live
    .replace(/\\/g, '\\\\')
    .replace(/`/g, '\\`')
    .replace(/\$/g, '\\$')
    .replace(/<\/script>/g, '<\\/script>');

const liveConst = `\nconst LIVE_DETECTION_HTML = \`${liveEscaped}\`;\n`;

// 4. Inject the string before FONTS
dash = dash.replace('const FONTS = ', liveConst + '\nconst FONTS = ');

// 5. Add Live Camera to Navigation
dash = dash.replace(
  'const NAV=[{id:"dashboard",icon:"⊞",label:"Dashboard"},{id:"log",icon:"≡",label:"Detections"},',
  'const NAV=[{id:"dashboard",icon:"⊞",label:"Dashboard"},{id:"live",icon:"🎥",label:"Live Camera"},{id:"log",icon:"≡",label:"Detections"},'
);

// 6. Add the iframe view in the content area
dash = dash.replace(
  '{view==="users"&&(',
  '{view==="live"&&<iframe srcDoc={LIVE_DETECTION_HTML} style={{width:"100%",height:"100%",border:"none"}} allow="camera; microphone"></iframe>}\n          {view==="users"&&('
);

fs.writeFileSync('index.html', dash);
console.log("Successfully merged into index.html!");
