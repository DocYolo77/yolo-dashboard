(()=>{
  const key='yolo-color-mode',root=document.documentElement;
  let button;
  function apply(mode){
    const light=mode==='light';
    root.dataset.theme=light?'light':'dark';
    if(button){
      button.textContent=light?'☾ Dunkel':'☀ Hell';
      button.title=light?'Dunklen Modus aktivieren':'Hellen Modus aktivieren';
      button.setAttribute('aria-label',button.title);
    }
  }
  try{apply(localStorage.getItem(key));}catch{apply('dark');}
  addEventListener('storage',e=>{if(e.key===key)apply(e.newValue);});
  addEventListener('DOMContentLoaded',()=>{
    button=document.createElement('button');
    button.className='mode-switch';
    button.type='button';
    apply(root.dataset.theme);
    button.onclick=()=>{
      apply(root.dataset.theme==='light'?'dark':'light');
      try{localStorage.setItem(key,root.dataset.theme);}catch{}
    };
    document.querySelector('.topbar .brand').after(button);
  });
})();
