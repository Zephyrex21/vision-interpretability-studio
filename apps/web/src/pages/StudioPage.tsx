import { useSearchParams } from 'react-router-dom';
import { WorkbenchProvider } from '../state/WorkbenchContext';
import { normalizeTab } from '../state/workbench-context';
import { WorkbenchShell } from '../components/workbench/WorkbenchShell';

export function StudioPage() {
  const [searchParams, setSearchParams] = useSearchParams();
  const activeTab = normalizeTab(searchParams.get('tab'));

  return (
    <WorkbenchProvider
      controlledTab={activeTab}
      onTabChange={(tab) => {
        if (tab === activeTab) return;
        const params = new URLSearchParams(searchParams);
        params.set('tab', tab);
        setSearchParams(params);
      }}
    >
      <WorkbenchShell />
    </WorkbenchProvider>
  );
}
