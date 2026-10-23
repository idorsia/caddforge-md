/** Guided analysis authoring inside the common job builder; no scientific execution. */
export function mount(host, initial) {
  let context=initial, fields=[], saved=JSON.stringify(context.config.analysis||{}), dirty=false;
  const key=`caddforge:gamd-analysis-editor:${context.draftId}`;
  let draft=structuredClone(context.config.analysis||{cvs:[],profiles:[],external_tables:[]});
  try {const retained=JSON.parse(localStorage.getItem(key)||'null');if(retained?.saved===saved){draft=retained.draft;dirty=true;context.setDirty(true);}}catch{}
  const root=document.createElement('div');root.className='stack';host.append(root);
  const text=(tag,value,className='')=>{const el=document.createElement(tag);el.textContent=value;el.className=className;return el;};
  const button=(label,action,primary=false)=>{const el=text('button',label,`btn ${primary?'primary':''}`);el.type='button';el.onclick=action;return el;};
  const note=text('p','Diagnostics are always produced. Collective variables and free-energy profiles are optional. Selections use MDTraj syntax and are verified against the actual prepared topology in the worker.','muted');
  const status=text('p',''), errors=text('div','');errors.setAttribute('role','alert');
  function changed(){dirty=true;context.setDirty(true);status.textContent='Unsaved analysis changes';try{localStorage.setItem(key,JSON.stringify({saved,draft}));}catch{status.textContent+=' · browser storage unavailable';}}
  function edit(parent,label,value,onChange,type='text'){
    const wrap=text('label',label,'field');const input=document.createElement('input');input.type=type;input.value=value??'';
    input.oninput=()=>{onChange(type==='number'?(input.value===''?undefined:Number(input.value)):input.value);changed();};wrap.append(input);parent.append(wrap);return input;
  }
  function select(parent,label,options,value,onChange){const wrap=text('label',label,'field'), el=document.createElement('select');
    for(const [id,name] of options){const option=document.createElement('option');option.value=id;option.textContent=name;el.append(option);}el.value=value??'';
    el.onchange=()=>{onChange(el.value);changed();render();};wrap.append(el);parent.append(wrap);return el;
  }
  function field(parent,path,getValue,onChange,title){const box=document.createElement('div');parent.append(box);fields.push(context.mountField(box,path,{getValue,onChange:value=>{onChange(value);changed();},title}));}
  function addCV(kind='distance'){
    const n=(draft.cvs||[]).length+1;
    draft.cvs=[...(draft.cvs||[]),{name:kind==='rmsd'?`backbone_rmsd_${n}`:`cv_${n}`,kind,selections:kind==='rmsd'?['protein and backbone']:Array(kind==='dihedral'?4:kind==='distance'?2:0).fill(''),align_selection:'protein and backbone',reference_path:null,column:null,units:kind==='dihedral'?'degree':kind==='external'?'':'nm',periodic:kind==='dihedral'}];changed();render();
  }
  async function save(){context.setBusy(true);errors.replaceChildren();
    try{
      const result=await context.apiPost(`/api/v1/gui/tools/${context.toolId}/validate-field`,{body:JSON.stringify({field:'analysis',value:draft}),signal:context.signal});
      if(context.signal.aborted)return;
      if(!result.valid){for(const error of result.errors)errors.append(text('p',`${error.loc.join('.')}: ${error.msg}`,'field-error'));return;}
      draft=result.value;saved=JSON.stringify(draft);dirty=false;
      context.onChange({analysis:draft,__gui_editor_state:{...(context.config.__gui_editor_state||{}),'collective-variables':{dirty:false}}});
      try{localStorage.removeItem(key);}catch{}status.textContent='Analysis settings saved';render();
    }catch(error){if(!context.signal.aborted)errors.append(text('p',error.message,'field-error'));}finally{context.setBusy(false);}
  }
  function render(){for(const f of fields)f.dispose();fields=[];root.replaceChildren(note,status,errors);
    const toolbar=document.createElement('div');toolbar.className='flex';
    toolbar.append(button('Add collective variable',()=>addCV()),button('Add backbone RMSD template',()=>addCV('rmsd')),button('Save analysis settings',()=>void save(),true));root.append(toolbar);
    if(!(draft.cvs||[]).length)root.append(text('p','Diagnostics only · no collective variables or free-energy profiles configured.','notice'));
    for(const [index,cv] of (draft.cvs||[]).entries()){
      const card=document.createElement('section');card.className='panel panel-body';card.append(text('h3',`Collective variable ${index+1}`));
      const grid=document.createElement('div');grid.className='fields';card.append(grid);
      edit(grid,'Name',cv.name,value=>{const old=cv.name;cv.name=value;for(const p of draft.profiles||[])p.cvs=p.cvs.map(n=>n===old?value:n);});
      select(grid,'Type',[['distance','Distance (nm)'],['dihedral','Dihedral (degrees)'],['rmsd','RMSD (nm)'],['external','External observations']],cv.kind,value=>{
        cv.kind=value;cv.selections=Array(value==='distance'?2:value==='dihedral'?4:value==='rmsd'?1:0).fill('');cv.reference_path=null;cv.column=null;cv.units=value==='dihedral'?'degree':value==='external'?'':'nm';cv.periodic=value==='dihedral';
      });
      for(let i=0;i<cv.selections.length;i++)edit(grid,`Selection ${i+1}`,cv.selections[i],value=>{cv.selections[i]=value;});
      if(cv.kind==='distance'||cv.kind==='dihedral')card.append(text('p','Each selection must resolve to exactly one atom. Atom indices refer to the prepared simulation topology.','muted small'));
      if(cv.kind==='rmsd'){
        edit(grid,'Alignment selection',cv.align_selection,value=>{cv.align_selection=value;});
        field(card,['analysis','cvs',index,'reference_path'],()=>cv.reference_path,value=>{cv.reference_path=value;},'Optional common RMSD reference');
        card.append(text('p','Without an explicit reference the existing analysis reference policy is used; resolved atom selections and reference hashes are recorded.','muted small'));
      }
      if(cv.kind==='external'){
        edit(grid,'CSV value column',cv.column,value=>{cv.column=value;});edit(grid,'Units',cv.units,value=>{cv.units=value;});
        select(grid,'Periodic domain',[['false','Not periodic'],['true','Periodic']],String(cv.periodic),v=>{cv.periodic=v==='true';});
      }
      card.append(button('Remove variable',()=>{
        if((draft.profiles||[]).some(p=>p.cvs.includes(cv.name))){errors.replaceChildren(text('p','Remove referencing profiles before deleting this variable.','field-error'));return;}
        draft.cvs.splice(index,1);changed();render();
      }));root.append(card);
    }
    root.append(button('Add free-energy profile',()=>{if(!draft.cvs?.length){errors.replaceChildren(text('p','Add a collective variable first.','field-error'));return;}draft.profiles=[...(draft.profiles||[]),{name:`profile_${(draft.profiles||[]).length+1}`,cvs:[draft.cvs[0].name],edges:[[]]}];changed();render();}));
    for(const [index,profile] of (draft.profiles||[]).entries()){
      const card=document.createElement('section');card.className='panel panel-body';card.append(text('h3',`Free-energy profile ${index+1}`));
      const grid=document.createElement('div');grid.className='fields';card.append(grid);
      edit(grid,'Profile name',profile.name,value=>{profile.name=value;});
      select(grid,'Dimensions',[['1','One dimension'],['2','Two dimensions']],String(profile.cvs.length),value=>{profile.cvs=Array.from({length:Number(value)},(_,i)=>profile.cvs[i]||draft.cvs[i]?.name||draft.cvs[0]?.name);profile.edges=profile.cvs.map((_,i)=>profile.edges[i]||[]);});
      for(let axis=0;axis<profile.cvs.length;axis++){
        select(grid,`Axis ${axis+1}`,draft.cvs.map(c=>[c.name,`${c.name} (${c.units||'units required'})`]),profile.cvs[axis],value=>{profile.cvs[axis]=value;});
        const wrap=document.createElement('div');wrap.className='field full';const label=text('label',`Explicit bin edges · axis ${axis+1}`), input=document.createElement('textarea');input.rows=2;input.value=profile.edges[axis].join(', ');
        input.oninput=()=>{profile.edges[axis]=input.value.trim()?input.value.split(/[\s,]+/).map(Number):[];changed();};label.append(input);wrap.append(label);
        const range=document.createElement('div');range.className='fields';let start,end,bins;
        edit(range,'Minimum',undefined,v=>{start=v;},'number');edit(range,'Maximum',undefined,v=>{end=v;},'number');edit(range,'Number of bins',undefined,v=>{bins=v;},'number');
        range.append(button('Build explicit edges',()=>{if(!Number.isFinite(start)||!Number.isFinite(end)||end<=start||!Number.isInteger(bins)||bins<2||bins>10000){errors.replaceChildren(text('p','Enter finite increasing bounds and 2–10000 bins, or edit explicit edges directly.','field-error'));return;}profile.edges[axis]=Array.from({length:bins+1},(_,i)=>start+(end-start)*i/bins);changed();render();}));
        wrap.append(range);grid.append(wrap);
      }
      card.append(text('p','Bin edges must be explicit, increasing and expressed in each CV’s units. Dihedral domains must span 360 degrees. Unsupported bins remain unavailable; sampling screens do not establish convergence.','muted small'),button('Remove profile',()=>{draft.profiles.splice(index,1);changed();render();}));root.append(card);
    }
    const advanced=document.createElement('details');advanced.className='advanced';advanced.append(text('summary','Sampling thresholds and external data'));
    for(const name of ['min_bin_frames','bootstrap_samples','minimum_block_ps','minimum_blocks','anharmonicity_warning','external_tables'])field(advanced,['analysis',name],()=>draft[name],v=>{draft[name]=v;});
    root.append(advanced);
  }
  render();
  return {update(next){context=next;const value=JSON.stringify(next.config.analysis||{});if(!dirty&&value!==saved){saved=value;draft=structuredClone(next.config.analysis||{cvs:[],profiles:[],external_tables:[]});render();}},
    dispose(){for(const f of fields)f.dispose();root.remove();}};
}
