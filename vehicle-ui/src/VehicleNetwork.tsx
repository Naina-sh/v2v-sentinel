import { useEffect, useRef, useState } from "react";
import type { Alert } from "./types";

type VehicleType = Alert["vehicle_type"];
type PresenceKind = "join" | "leave" | "info";

interface NetworkVehicle {
  id: number;
  label: string;
  type: VehicleType;
  x: number;
  y: number;
  heading: number;
  speed: number;
  sourceAlertId?: string;
  joinedAt: number;
}

interface PresenceEvent {
  id: number;
  kind: PresenceKind;
  vehicleId: number | null;
  vehicleType?: VehicleType;
  message: string;
  elapsedSeconds: number;
}

const VEHICLE_TYPES: VehicleType[] = ["Car", "Truck", "Bike", "Ambulance"];
const TYPE_COLORS: Record<VehicleType, string> = {
  Ambulance: "#ff7d9c",
  Bike: "#f5bd63",
  Car: "#62e6b2",
  Truck: "#7cc7ff",
};
const TYPE_INITIALS: Record<VehicleType, string> = {
  Ambulance: "A",
  Bike: "B",
  Car: "C",
  Truck: "T",
};
const MIN_VEHICLES = 3;
const MAX_VEHICLES = 9;
const LINK_RANGE = 285;

function randomVehicleType(): VehicleType {
  return VEHICLE_TYPES[Math.floor(Math.random() * VEHICLE_TYPES.length)];
}

function graphY(y: number): number {
  return Math.max(48, Math.min(472, y * 0.56));
}

function formatElapsed(totalSeconds: number): string {
  const minutes = Math.floor(totalSeconds / 60);
  const seconds = totalSeconds % 60;
  return `${String(minutes).padStart(2, "0")}:${String(seconds).padStart(2, "0")}`;
}

export default function VehicleNetwork({
  alerts,
  selectedAlertId,
}: {
  alerts: Alert[];
  selectedAlertId: string;
}) {
  const [vehicles, setVehicles] = useState<NetworkVehicle[]>([]);
  const [events, setEvents] = useState<PresenceEvent[]>([]);
  const [paused, setPaused] = useState(false);
  const [joinedCount, setJoinedCount] = useState(0);
  const [leftCount, setLeftCount] = useState(0);

  const vehiclesRef = useRef<NetworkVehicle[]>([]);
  const nextIdRef = useRef(1001);
  const eventSeqRef = useRef(1);
  const startedAtRef = useRef(Date.now());
  const seededRef = useRef(false);
  const tickRef = useRef(0);

  useEffect(() => {
    vehiclesRef.current = vehicles;
  }, [vehicles]);

  const elapsedSeconds = () => Math.floor((Date.now() - startedAtRef.current) / 1000);

  function addEvent(kind: PresenceKind, vehicle: NetworkVehicle | null, message?: string) {
    const event: PresenceEvent = {
      id: eventSeqRef.current++,
      kind,
      vehicleId: vehicle?.id ?? null,
      vehicleType: vehicle?.type,
      message:
        message ??
        `${vehicle?.label} (${vehicle?.type}) ${kind === "join" ? "joined" : "left"} the network`,
      elapsedSeconds: elapsedSeconds(),
    };
    setEvents((current) => [event, ...current].slice(0, 6));
  }

  function spawnVehicle() {
    if (vehiclesRef.current.length >= MAX_VEHICLES) return;

    const id = nextIdRef.current++;
    const side = Math.floor(Math.random() * 4);
    let x = 60;
    let y = 60;
    let heading = 0;

    if (side === 0) {
      x = 45;
      y = 90 + Math.random() * 820;
      heading = (Math.random() - 0.5) * 0.7;
    } else if (side === 1) {
      x = 955;
      y = 90 + Math.random() * 820;
      heading = Math.PI + (Math.random() - 0.5) * 0.7;
    } else if (side === 2) {
      x = 90 + Math.random() * 820;
      y = 45;
      heading = Math.PI / 2 + (Math.random() - 0.5) * 0.7;
    } else {
      x = 90 + Math.random() * 820;
      y = 955;
      heading = -Math.PI / 2 + (Math.random() - 0.5) * 0.7;
    }

    const vehicle: NetworkVehicle = {
      id,
      label: `V-${id}`,
      type: randomVehicleType(),
      x,
      y,
      heading,
      speed: 48 + Math.random() * 52,
      joinedAt: Date.now(),
    };

    vehiclesRef.current = [...vehiclesRef.current, vehicle];
    setVehicles(vehiclesRef.current);
    setJoinedCount((count) => count + 1);
    addEvent("join", vehicle);
  }

  function removeRandomVehicle() {
    const current = vehiclesRef.current;
    if (current.length <= MIN_VEHICLES) return;

    const removed = current[Math.floor(Math.random() * current.length)];
    vehiclesRef.current = current.filter((vehicle) => vehicle.id !== removed.id);
    setVehicles(vehiclesRef.current);
    setLeftCount((count) => count + 1);
    addEvent("leave", removed);
  }

  function changePresence() {
    const online = vehiclesRef.current.length;
    if (online === 0) return;

    const shouldJoin =
      online < MIN_VEHICLES || (online < MAX_VEHICLES && Math.random() < 0.58);
    if (shouldJoin) {
      spawnVehicle();
    } else {
      removeRandomVehicle();
    }
  }

  useEffect(() => {
    if (seededRef.current || alerts.length === 0) return;
    seededRef.current = true;

    const seedVehicles = alerts.slice(0, 6).map((alert, index) => {
      const id = 1001 + index;
      return {
        id,
        label: `V-${id}`,
        type: alert.vehicle_type,
        x: alert.pos_x,
        y: alert.pos_y,
        heading: (((alert.pos_x + alert.pos_y) % 360) * Math.PI) / 180,
        speed: Math.min(alert.speed, 110),
        sourceAlertId: alert.alert_id,
        joinedAt: Date.now(),
      };
    });

    nextIdRef.current = 1001 + seedVehicles.length;
    vehiclesRef.current = seedVehicles;
    setVehicles(seedVehicles);
    setJoinedCount(seedVehicles.length);
    setEvents([
      {
        id: eventSeqRef.current++,
        kind: "info",
        vehicleId: null,
        message: `${seedVehicles.length} recorded vehicles are online`,
        elapsedSeconds: 0,
      },
    ]);
  }, [alerts]);

  useEffect(() => {
    if (paused) return;

    const timer = window.setInterval(() => {
      tickRef.current += 1;

      setVehicles((current) =>
        current.map((vehicle) => {
          const distance = Math.max(4, vehicle.speed * 0.18);
          let x = vehicle.x + Math.cos(vehicle.heading) * distance;
          let y = vehicle.y + Math.sin(vehicle.heading) * distance;
          let heading = vehicle.heading;

          if (x < 35 || x > 965) {
            heading = Math.PI - heading;
            x = Math.max(35, Math.min(965, x));
          }
          if (y < 35 || y > 965) {
            heading = -heading;
            y = Math.max(35, Math.min(965, y));
          }

          return { ...vehicle, x, y, heading };
        }),
      );

      if (tickRef.current % 4 === 0) changePresence();
    }, 750);

    return () => window.clearInterval(timer);
    // changePresence intentionally uses refs and stable state setters.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [paused]);

  const links: Array<[NetworkVehicle, NetworkVehicle]> = [];
  for (let i = 0; i < vehicles.length; i += 1) {
    for (let j = i + 1; j < vehicles.length; j += 1) {
      const first = vehicles[i];
      const second = vehicles[j];
      const distance = Math.hypot(first.x - second.x, first.y - second.y);
      if (distance <= LINK_RANGE) links.push([first, second]);
    }
  }

  return (
    <section className="card network-card" aria-label="Vehicle network presence">
      <div className="card-heading network-heading">
        <div>
          <span className="eyebrow">VEHICLE NETWORK PRESENCE</span>
          <h2>Vehicles joining and leaving</h2>
        </div>
        <div className="network-controls">
          <button type="button" onClick={spawnVehicle} disabled={vehicles.length >= MAX_VEHICLES}>
            + Join vehicle
          </button>
          <button
            type="button"
            onClick={removeRandomVehicle}
            disabled={vehicles.length <= MIN_VEHICLES}
          >
            − Vehicle leaves
          </button>
          <button type="button" onClick={() => setPaused((value) => !value)}>
            {paused ? "Resume" : "Pause"}
          </button>
        </div>
      </div>

      <div className="network-stats" aria-live="polite">
        <span>
          <strong>{vehicles.length}</strong> online
        </span>
        <span>
          <strong>{joinedCount}</strong> joined
        </span>
        <span>
          <strong>{leftCount}</strong> left
        </span>
        <span>
          <strong>{links.length}</strong> active links
        </span>
        <span className={paused ? "network-state paused" : "network-state"}>
          {paused ? "Simulation paused" : "Simulation running"}
        </span>
      </div>

      <div className="network-body">
        <div className="network-graph-wrap">
          {vehicles.length === 0 ? (
            <div className="network-empty">Waiting for vehicles to join…</div>
          ) : (
            <svg
              className="network-graph"
              viewBox="0 0 1000 560"
              role="img"
              aria-label="Graph of vehicles currently connected to the V2V network"
            >
              {Array.from({ length: 9 }, (_, index) => (
                <line
                  key={`v-${index}`}
                  className="network-grid-line"
                  x1={(index + 1) * 100}
                  y1="0"
                  x2={(index + 1) * 100}
                  y2="560"
                />
              ))}
              {Array.from({ length: 5 }, (_, index) => (
                <line
                  key={`h-${index}`}
                  className="network-grid-line"
                  x1="0"
                  y1={(index + 1) * 100}
                  x2="1000"
                  y2={(index + 1) * 100}
                />
              ))}

              {links.map(([first, second]) => (
                <line
                  key={`${first.id}-${second.id}`}
                  className="network-link"
                  x1={first.x}
                  y1={graphY(first.y)}
                  x2={second.x}
                  y2={graphY(second.y)}
                />
              ))}

              {vehicles.map((vehicle) => {
                const cy = graphY(vehicle.y);
                const selected = vehicle.sourceAlertId === selectedAlertId;
                const isNew = Date.now() - vehicle.joinedAt < 3000;
                const labelAnchor = vehicle.x < 165 ? "start" : vehicle.x > 835 ? "end" : "middle";
                const labelX =
                  vehicle.x < 165 ? vehicle.x - 34 : vehicle.x > 835 ? vehicle.x + 34 : vehicle.x;
                return (
                  <g key={vehicle.id}>
                    <title>{`${vehicle.label} · ${vehicle.type} · ${Math.round(vehicle.speed)} km/h`}</title>
                    <circle className="vehicle-range" cx={vehicle.x} cy={cy} r="88" />
                    {selected && (
                      <circle className="vehicle-selected-ring" cx={vehicle.x} cy={cy} r="34" />
                    )}
                    <circle
                      className={isNew ? "vehicle-node vehicle-node-new" : "vehicle-node"}
                      cx={vehicle.x}
                      cy={cy}
                      r="25"
                      fill={TYPE_COLORS[vehicle.type]}
                    />
                    <text className="vehicle-initial" x={vehicle.x} y={cy + 8} textAnchor="middle">
                      {TYPE_INITIALS[vehicle.type]}
                    </text>
                    <text className="vehicle-id-label" x={labelX} y={cy + 52} textAnchor={labelAnchor}>
                      {selected ? `${vehicle.label} · selected` : vehicle.label}
                    </text>
                    <text className="vehicle-type-label" x={labelX} y={cy + 74} textAnchor={labelAnchor}>
                      {vehicle.type}
                    </text>
                  </g>
                );
              })}
            </svg>
          )}
        </div>

        <div className="presence-feed" aria-live="polite">
          <div className="presence-feed-heading">
            <span>JOIN / LEAVE FEED</span>
            <span className="mono">{paused ? "PAUSED" : "LIVE DEMO"}</span>
          </div>
          {events.length === 0 ? (
            <p className="presence-empty">Vehicle entry and exit events will appear here.</p>
          ) : (
            events.map((event) => (
              <div className={`presence-event ${event.kind}`} key={event.id}>
                <span className="presence-event-icon" aria-hidden="true">
                  {event.kind === "join" ? "↗" : event.kind === "leave" ? "↙" : "●"}
                </span>
                <span className="presence-event-text">
                  <strong>{event.kind === "join" ? "JOINED" : event.kind === "leave" ? "LEFT" : "NETWORK"}</strong>
                  <small>{event.message}</small>
                </span>
                <span className="mono presence-time">T+{formatElapsed(event.elapsedSeconds)}</span>
              </div>
            ))
          )}
        </div>
      </div>

      <p className="card-note">
        Simple presence simulation: vehicles enter at an edge, travel, link when they are near other
        vehicles, and leave automatically. This visual does not change the investigation evidence.
      </p>
    </section>
  );
}
