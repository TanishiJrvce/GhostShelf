"""Push committed non-LFS project contents without rewriting the main work branch."""
import os,subprocess,tempfile

def run(*args,env=None,input=None):return subprocess.check_output(['git',*args],env=env,input=input)

def main():
    fd,path=tempfile.mkstemp();os.close(fd);os.unlink(path);env={**os.environ,'GIT_INDEX_FILE':path}
    try:
        head=run('rev-parse','HEAD').decode().strip();parent=run('rev-parse','codex/code-backup').decode().strip()
        run('read-tree',head,env=env)
        attrs=run('check-attr','-z','--stdin','filter',input=run('ls-files','-z',env=env)).split(b'\0')
        remove=[attrs[i] for i in range(0,len(attrs)-2,3) if attrs[i+2]==b'lfs']
        run('update-index','--force-remove','-z','--stdin',env=env,input=b'\0'.join(remove)+b'\0')
        tree=run('write-tree',env=env).decode().strip()
        commit=run('commit-tree',tree,'-p',parent,input=('Non-LFS project backup from '+head+'\n').encode()).decode().strip()
        run('update-ref','refs/heads/codex/code-backup',commit)
        subprocess.run(['git','-c','credential.https://github.com.username=TanishiJrvce','push','origin','codex/code-backup'],env={**os.environ,'GIT_LFS_SKIP_PUSH':'1'},check=True)
        print(commit,flush=True)
    finally:
        if os.path.exists(path):os.unlink(path)

if __name__=='__main__':main()
