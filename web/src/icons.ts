// Line icons for resources and development cards: one 24x24 grid, a bright 1.6px stroke in the card's colour
// (currentColor) over a faint tinted fill, so they read as lit panel glyphs on the dark HUD.
const svg = (body: string, size = 26) =>
  `<svg class="ico" viewBox="0 0 24 24" width="${size}" height="${size}" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true" focusable="false">${body}</svg>`;
const F = `fill="currentColor" fill-opacity=".2"`;

const RES_BODY: Record<string, string> = {
  // pine: three stacked tiers on a trunk
  wood: `<path d="M12 2.5 7.2 9h2.6L5.5 14.5h3.3L4.5 20h15l-4.3-5.5h3.3L14.2 9h2.6z" ${F}/><path d="M12 20v2.2"/>`,
  // brick wall: three courses, staggered joints
  brick: `<rect x="3" y="4.5" width="18" height="15" rx="1.5" ${F}/><path d="M3 9.5h18M3 14.5h18M10 4.5v5M16 9.5v5M7 14.5v5M14 14.5v5"/>`,
  // sheep: cloud fleece, small head, two legs
  sheep: `<path d="M6.5 8.2a3.3 3.3 0 0 1 5.6-1.4 3.3 3.3 0 0 1 5.4 2 3 3 0 0 1 .3 5.7H7.2a3.2 3.2 0 0 1-.7-6.3z" ${F}/><path d="M9 14.9V19M15 14.9V19"/><circle cx="19.2" cy="10.8" r="1.6" ${F}/>`,
  // wheat: stem with grain pairs
  wheat: `<path d="M12 22V8"/><path d="M12 8c-2.6-.4-3.2-2.6-3-4.5 2.4.2 3.3 1.9 3 4.5zM12 8c2.6-.4 3.2-2.6 3-4.5-2.4.2-3.3 1.9-3 4.5z" ${F}/><path d="M12 14c-2.8-.2-3.8-2.3-3.7-4.2 2.6.1 3.8 1.8 3.7 4.2zM12 14c2.8-.2 3.8-2.3 3.7-4.2-2.6.1-3.8 1.8-3.7 4.2z" ${F}/><path d="M12 19.5c-2.6-.2-3.6-2.1-3.5-3.8 2.5.1 3.6 1.6 3.5 3.8zM12 19.5c2.6-.2 3.6-2.1 3.5-3.8-2.5.1-3.6 1.6-3.5 3.8z" ${F}/><path d="M12 3.2V1.8"/>`,
  // ore: faceted crystal
  ore: `<path d="M12 2.5 19.5 8v8L12 21.5 4.5 16V8z" ${F}/><path d="M4.5 8 12 12.5 19.5 8M12 12.5v9M12 2.5v10"/>`,
};

const DEV_BODY: Record<string, string> = {
  // knight: sword
  KNIGHT: `<path d="M18.5 3.5 20.5 5.5 11 15 8.5 15.5 9 13z" ${F}/><path d="M7 14.5 9.5 17M5 19l2.2-2.2M4.2 19.8 5.5 21"/>`,
  // year of plenty: big and small sparkle
  YEAR_OF_PLENTY: `<path d="M10.5 3c.6 4.2 2.3 5.9 6.5 6.5-4.2.6-5.9 2.3-6.5 6.5-.6-4.2-2.3-5.9-6.5-6.5 4.2-.6 5.9-2.3 6.5-6.5z" ${F}/><path d="M18 14.5c.3 2 1.1 2.8 3 3.1-1.9.3-2.7 1.1-3 3.1-.3-2-1.1-2.8-3-3.1 1.9-.3 2.7-1.1 3-3.1z" ${F}/>`,
  // monopoly: crown
  MONOPOLY: `<path d="M3.5 18.5 2.5 7.5 8 12l4-7 4 7 5.5-4.5-1 11z" ${F}/><path d="M3.5 21h17"/>`,
  // road building: a road receding to the horizon
  ROAD_BUILDING: `<path d="M9.5 3h5l5 18h-15z" ${F}/><path d="M12 5v2.5M12 10.5v3M12 16.5V20"/>`,
  // victory point: hex-cut star
  VICTORY_POINT: `<path d="m12 2.8 2.7 5.6 6.1.9-4.4 4.3 1 6.1L12 16.8l-5.4 2.9 1-6.1-4.4-4.3 6.1-.9z" ${F}/>`,
};

export const resIcon = (r: string, size = 26) => svg(RES_BODY[r] ?? `<circle cx="12" cy="12" r="6"/>`, size);
export const devIcon = (k: string, size = 26) => svg(DEV_BODY[k] ?? `<circle cx="12" cy="12" r="6"/>`, size);

// Interface glyphs: player-row stats, award badges and the action bar. Same grid and stroke as the card icons.
const UI_BODY: Record<string, string> = {
  cards: `<rect x="3" y="7" width="11.5" height="14" rx="2" ${F}/><path d="M8 4h9a2.5 2.5 0 0 1 2.5 2.5V17"/>`,
  devcard: `<rect x="5" y="3" width="14" height="18" rx="2.5" ${F}/><path d="m12 8 1.3 2.7 3 .4-2.2 2.1.5 3-2.6-1.5-2.6 1.5.5-3-2.2-2.1 3-.4z"/>`,
  army: `<path d="M5 20v-7a7 7 0 0 1 14 0v7z" ${F}/><path d="M5 13.5h14M12 6.2v7.3M9 20v-3.5h6V20"/>`,
  route: `<circle cx="5.5" cy="18.5" r="2.3" ${F}/><circle cx="18.5" cy="5.5" r="2.3" ${F}/><path d="M8 18.5h6.5a3.5 3.5 0 0 0 0-7h-5a3.5 3.5 0 0 1 0-6H16"/>`,
  roll: `<rect x="3.5" y="3.5" width="17" height="17" rx="4" ${F}/><circle cx="8.5" cy="8.5" r=".9" fill="currentColor"/><circle cx="12" cy="12" r=".9" fill="currentColor"/><circle cx="15.5" cy="15.5" r=".9" fill="currentColor"/>`,
  build: `<path d="M3.5 11.2 12 4l8.5 7.2V20h-17z" ${F}/><path d="M10 20v-5.5h4V20"/>`,
  buy: `<rect x="4.5" y="3" width="12.5" height="17" rx="2.3" ${F}/><path d="M20 12v6M17 15h6" transform="translate(-1.5 1.5)"/>`,
  play: `<rect x="4.5" y="3" width="15" height="18" rx="2.5" ${F}/><path d="M10.2 8.5v7l5.6-3.5z"/>`,
  bank: `<path d="M3 9.5 12 4l9 5.5z" ${F}/><path d="M6 12v5M10 12v5M14 12v5M18 12v5M3.5 20h17"/>`,
  players: `<circle cx="9" cy="8" r="3.3" ${F}/><path d="M3 20a6 6 0 0 1 12 0z" ${F}/><path d="M15.5 5.2a3.3 3.3 0 0 1 0 5.8M17.5 14.5A6 6 0 0 1 21 20"/>`,
  deal: `<path d="M6 3h9l4 4v14H6z" ${F}/><path d="m9 14 2.2 2.2L16 11.5"/>`,
  trade: `<path d="M4 8.5h14.5L15 5M20 15.5H5.5L9 19"/>`,
  end: `<path d="M5 5.5 14 12 5 18.5zM18 5v14" ${F}/>`,
};
export const uiIcon = (k: string, size = 16) => svg(UI_BODY[k] ?? `<circle cx="12" cy="12" r="6"/>`, size);

/** A resource icon in its own colour, for use inside a line of text. */
export const resTag = (r: string, size = 18) => `<span class="ri res-${r}" role="img" aria-label="${r}" title="${r}">${resIcon(r, size)}</span>`;

/** A standalone SVG document of a resource icon in a fixed colour, for drawing onto a canvas (the 3D port badges). */
export const resIconImageSrc = (r: string, color: string) =>
  "data:image/svg+xml;charset=utf-8," + encodeURIComponent(
    resIcon(r, 96).replace("<svg ", `<svg xmlns="http://www.w3.org/2000/svg" `).replace(/currentColor/g, color));
