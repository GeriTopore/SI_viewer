import type { ReactNode } from "react";

/** The small line icons of buttons, rows and toolbars: a 14 px box, one
 * stroke, the colour of the text around them. ``inline``: within a line of
 * text (in a button of its own the icon is centred). */
function Icon({ inline, children }: { inline?: boolean; children: ReactNode }) {
  return (
    <svg
      className={inline ? "icon inline" : "icon"}
      width="14"
      height="14"
      viewBox="0 0 14 14"
      fill="none"
      stroke="currentColor"
      strokeWidth="1.5"
      strokeLinecap="round"
      strokeLinejoin="round"
      aria-hidden
    >
      {children}
    </svg>
  );
}

const CHEVRONS = {
  down: "M3.5 5.5 7 9l3.5-3.5",
  up: "M3.5 8.5 7 5l3.5 3.5",
  right: "M5.5 3.5 9 7l-3.5 3.5",
  left: "M8.5 3.5 5 7l3.5 3.5",
};

export const Chevron = ({ dir, inline }: { dir: keyof typeof CHEVRONS; inline?: boolean }) => (
  <Icon inline={inline}><path d={CHEVRONS[dir]} /></Icon>
);

export const CloseIcon = ({ inline }: { inline?: boolean }) => (
  <Icon inline={inline}><path d="m3.5 3.5 7 7m0-7-7 7" /></Icon>
);

export const CheckIcon = ({ inline }: { inline?: boolean }) => (
  <Icon inline={inline}><path d="m3 7.5 2.8 2.8L11 4.2" /></Icon>
);

export const CopyIcon = () => (
  <Icon><rect x="5" y="5" width="7" height="7" rx="1.5" /><path d="M9 5V3.5A1.5 1.5 0 0 0 7.5 2h-4A1.5 1.5 0 0 0 2 3.5v4A1.5 1.5 0 0 0 3.5 9H5" /></Icon>
);

/** To the folder above. */
export const UpIcon = () => <Icon><path d="M7 12V2.5M3 6.5l4-4 4 4" /></Icon>;

/** Pick something in a plot. */
export const TargetIcon = () => <Icon><circle cx="7" cy="7" r="3.5" /><path d="M7 1.5v3m0 5v3M1.5 7h3m5 0h3" /></Icon>;

/** Turned a step: anticlockwise, or clockwise (its mirror image). */
export const RotateIcon = ({ clockwise }: { clockwise?: boolean }) => (
  <Icon>
    <path d="M2.5 2v3.2h3.2M2.8 5A4.8 4.8 0 1 1 2.3 8" transform={clockwise ? "matrix(-1 0 0 1 14 0)" : undefined} />
  </Icon>
);

/** The image tools. */
export const CursorIcon = () => <Icon><path d="M7 1.5v11M1.5 7h11" /></Icon>;
export const LineIcon = () => <Icon><path d="m2.5 11.5 9-9" /></Icon>;
export const RectIcon = () => <Icon><rect x="1.5" y="3" width="11" height="8" rx="0.5" /></Icon>;
export const EllipseIcon = () => <Icon><ellipse cx="7" cy="7" rx="5.5" ry="4.5" /></Icon>;
export const PolygonIcon = () => <Icon><path d="m7 1.8 5.3 3.9-2 6.3H3.7l-2-6.3z" /></Icon>;
