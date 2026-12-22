export type Policy = {id:string; alpha:number; seed:number; strategy:string; groups:string[]};
export type ActionAvailability = {hours:number; reduce:number; hold:number; increase:number; hold_only:number};
export type Scenario = {id:number; group:string; app_id:string; gpu_type:string; hours:number; start_time_s:number; end_time_s:number; effective_hours:number; initial_gpu:number; historical_levels:number[]; demand:{mean:number; min:number; max:number; p95:number}; action_availability:Record<string,ActionAvailability>};
export type Catalog = {policies:Policy[]; scenarios:Scenario[]; groups:string[]};
export type Row = Record<string, string|number|boolean|null>;
export type SimulationStep = Record<string, unknown> & {action_mask?: boolean[]; action_candidates?: (number|null)[]; q_values?: (number|null)[]; q_state_seen?: boolean; previous_gpu?: number};
export type Simulation = {id:number|null; origin:string; reward_quantile:number; evaluation_quantile:number; metrics:Row; trajectory:SimulationStep[]};
const base = import.meta.env.VITE_API_BASE || '/api/v1';
async function request<T>(path:string, init?:RequestInit):Promise<T> { const res=await fetch(base+path,init); if(!res.ok) {let detail=res.statusText; try {detail=(await res.json()).detail || detail} catch {} throw new Error(String(detail))} return res.json() }
export const api = {
  catalog:()=>request<Catalog>('/catalog'),
  results:(name:string)=>request<Row[]>('/results/'+name),
  simulate:(policy_id:string,scenario_id:number,quantile:number)=>request<Simulation>('/simulations',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({policy_id,scenario_id,quantile})})
};
