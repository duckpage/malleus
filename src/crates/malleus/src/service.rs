//! `malleus service install|uninstall`: run `serve` as a systemd user unit, without a container runtime (#245).
//!
//! Two files per instance (`--name`, default `malleus`): the unit (`~/.config/systemd/user/<name>.service`),
//! rewritten on every install so it follows the binary, and its settings (`~/.config/malleus/<name>.env`, mode 600),
//! written once and then left to the user. A unit of that name this command did not write (a Podman quadlet is one)
//! is never touched.

use anyhow::{Context, Result, bail, ensure};
use std::fs;
use std::io::{Read, Write};
use std::os::unix::fs::{OpenOptionsExt, PermissionsExt};
use std::os::unix::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::Command;

/// The first line of every unit this command writes: what tells ours from someone else's.
const MARK: &str = "# Written by `malleus service install`";

/// What `service install` was asked for.
pub struct Install {
    pub name: String,
    pub models_dir: PathBuf,
    pub host: String,
    pub port: u16,
    pub api_key: Option<String>,
    pub ctx: Option<String>,
    pub force: bool,
    pub no_start: bool,
}

struct Paths {
    unit_name: String,
    unit: PathBuf,
    env: PathBuf,
}

fn paths(name: &str) -> Result<Paths> {
    ensure!(
        !name.is_empty() && name.chars().all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_'),
        "--name takes letters, digits, '-' and '_'"
    );
    let config = match std::env::var("XDG_CONFIG_HOME").ok().filter(|v| !v.is_empty()) {
        Some(c) => PathBuf::from(c),
        None => PathBuf::from(std::env::var("HOME").context("HOME is not set")?).join(".config"),
    };
    Ok(Paths {
        unit_name: format!("{name}.service"),
        unit: config.join("systemd").join("user").join(format!("{name}.service")),
        env: config.join("malleus").join(format!("{name}.env")),
    })
}

/// Where a unit of this name lives if it is not ours (a quadlet, a hand-written file), looked up in systemd's user
/// unit search path rather than asked of `systemctl`: spawning a child links a glibc 2.39 symbol (#245).
fn foreign_unit(p: &Paths) -> Option<String> {
    if p.unit.exists() {
        let ours = fs::read_to_string(&p.unit).is_ok_and(|s| s.starts_with(MARK));
        return (!ours).then(|| p.unit.display().to_string());
    }
    let env = |k: &str| std::env::var(k).ok().filter(|v| !v.is_empty());
    let home = PathBuf::from(env("HOME").unwrap_or_default());
    let config = env("XDG_CONFIG_HOME").map_or(home.join(".config"), PathBuf::from);
    let data = env("XDG_DATA_HOME").map_or(home.join(".local/share"), PathBuf::from);
    let mut dirs = vec![config.join("systemd/user"), data.join("systemd/user")];
    if let Some(rt) = env("XDG_RUNTIME_DIR").map(PathBuf::from) {
        for d in ["generator.early", "generator", "generator.late", "user", "transient"] {
            dirs.push(rt.join("systemd").join(d));
        }
    }
    for d in [
        "/etc/xdg/systemd/user",
        "/etc/systemd/user",
        "/run/systemd/user",
        "/usr/local/share/systemd/user",
        "/usr/share/systemd/user",
        "/usr/local/lib/systemd/user",
        "/usr/lib/systemd/user",
    ] {
        dirs.push(d.into());
    }
    let found = dirs
        .iter()
        .map(|d| d.join(&p.unit_name))
        .find(|f| f.exists() && *f != p.unit);
    // A quadlet becomes a unit only at the next daemon-reload: its source counts too.
    let quadlet = config
        .join("containers/systemd")
        .join(p.unit_name.replace(".service", ".container"));
    found
        .or(quadlet.exists().then_some(quadlet))
        .map(|f| f.display().to_string())
}

pub fn install(mut o: Install) -> Result<()> {
    // The unit does not run from this shell's directory.
    o.models_dir = std::path::absolute(&o.models_dir)?;
    let p = paths(&o.name)?;
    if let Some(from) = foreign_unit(&p) {
        bail!(
            "{} already exists and was not written by this command ({from}); stop and remove that deployment, \
             or install this one under another --name",
            p.unit_name
        );
    }
    let exe = stable_exe()?;

    if p.env.exists() && !o.force {
        println!("keeping {} (pass --force to rewrite it)", p.env.display());
    } else {
        // Reachable from the network means a key: an open port on a LAN would serve anyone.
        let key = match (&o.api_key, is_loopback(&o.host)) {
            (Some(k), _) => Some(k.clone()),
            (None, false) => Some(random_key()?),
            (None, true) => None,
        };
        fs::create_dir_all(p.env.parent().unwrap())?;
        let mut f = fs::OpenOptions::new()
            .write(true)
            .create(true)
            .truncate(true)
            .mode(0o600)
            .open(&p.env)
            .with_context(|| format!("writing {}", p.env.display()))?;
        f.write_all(render_env(&o, key.as_deref()).as_bytes())?;
        fs::set_permissions(&p.env, fs::Permissions::from_mode(0o600))?;
        println!("wrote {}", p.env.display());
        if let (Some(k), None) = (&key, &o.api_key) {
            println!("API key (also in that file): {k}");
        }
    }

    fs::create_dir_all(p.unit.parent().unwrap())?;
    fs::write(&p.unit, render_unit(&exe, &o.name)?).with_context(|| format!("writing {}", p.unit.display()))?;
    println!("wrote {}", p.unit.display());
    fs::create_dir_all(&o.models_dir).with_context(|| format!("creating {}", o.models_dir.display()))?;

    warn_gpu_access();
    if !lingering() {
        println!(
            "note: the unit runs only while you are logged in; to start it at boot run \
             `sudo loginctl enable-linger {}`",
            std::env::var("USER").unwrap_or_else(|_| "$USER".into())
        );
    }
    let u = p.unit_name.as_str();
    let done = if o.no_start {
        format!("enabled; start it with `systemctl --user start {u}`")
    } else {
        format!(
            "started; the first model load takes a while: `malleus health --port {}` answers once it is up, \
             `journalctl --user -u {u} -f` shows the log",
            o.port
        )
    };
    // restart, not start: a reinstall after an upgrade must run the new binary.
    exec_sh(
        r#"set -e
systemctl --user daemon-reload
systemctl --user enable --quiet "$1"
[ "$2" = 1 ] || systemctl --user restart "$1"
printf '%s\n' "$3""#,
        &[u, if o.no_start { "1" } else { "0" }, &done],
    )
}

pub fn uninstall(name: &str, purge: bool) -> Result<()> {
    let p = paths(name)?;
    if let Some(from) = foreign_unit(&p) {
        bail!(
            "{} was not written by `malleus service install` ({from}): leaving it alone",
            p.unit_name
        );
    }
    if purge && p.env.exists() {
        fs::remove_file(&p.env)?;
        println!("removed {}", p.env.display());
    } else if p.env.exists() {
        println!("kept {} (--purge removes it)", p.env.display());
    }
    println!("the models directory is left as it is");
    if !p.unit.exists() {
        println!("no {} to remove", p.unit.display());
        return Ok(());
    }
    let unit = p.unit.to_str().context("the unit's path is not UTF-8")?;
    // Not loaded is not an error: uninstall is what makes sure it is gone.
    exec_sh(
        r#"systemctl --user disable --now --quiet "$1" 2>/dev/null
rm -f "$2" && systemctl --user daemon-reload && printf 'removed %s\n' "$2""#,
        &[&p.unit_name, unit],
    )
}

fn render_env(o: &Install, key: Option<&str>) -> String {
    let mut s = String::from(
        "# Settings of the service, written by `malleus service install`. Any variable of docs/environment.md can\n\
         # go here; apply a change with `systemctl --user restart <name>`.\n\n",
    );
    s += &format!("MALLEUS_MODELS_DIR={}\n", o.models_dir.display());
    s += &format!("MALLEUS_HOST={}\n", o.host);
    s += &format!("MALLEUS_PORT={}\n", o.port);
    match key {
        Some(k) => s += &format!("MALLEUS_API_KEY={k}\n"),
        None => s += "#MALLEUS_API_KEY=\n",
    }
    match &o.ctx {
        Some(c) => s += &format!("MALLEUS_CTX={c}\n"),
        None => s += "#MALLEUS_CTX=auto\n",
    }
    s += "#MALLEUS_DEFAULT_MODEL=\n";
    s
}

fn render_unit(exe: &Path, name: &str) -> Result<String> {
    let exe = exe.to_str().context("the binary's path is not UTF-8")?;
    if exe.contains(['"', '\\', '\n', '%']) {
        bail!("the binary's path {exe:?} has characters a unit file cannot carry; install it elsewhere");
    }
    Ok(format!(
        "{MARK}; rewritten by the next install. Settings: %E/malleus/{name}.env\n\
         [Unit]\n\
         Description=Malleus inference server\n\
         After=network-online.target\n\
         \n\
         [Service]\n\
         EnvironmentFile=%E/malleus/{name}.env\n\
         # While %t/malleus.maintenance exists the unit refuses to start (scripts/maintenance.sh).\n\
         ExecCondition=/bin/sh -c '! test -e %t/malleus.maintenance'\n\
         ExecStart=\"{exe}\" serve\n\
         # A request past MALLEUS_REQUEST_TIMEOUT exits the process, since a kernel cannot be cancelled: restart it.\n\
         Restart=on-failure\n\
         RestartSec=5\n\
         TimeoutStartSec=15m\n\
         \n\
         [Install]\n\
         WantedBy=default.target\n"
    ))
}

/// The path the unit should run: the `malleus` on the PATH when it is this binary (a symlink the installer
/// repoints on upgrade), else the binary itself.
fn stable_exe() -> Result<PathBuf> {
    let me = std::env::current_exe().context("cannot find the running binary")?;
    let real = fs::canonicalize(&me).unwrap_or(me.clone());
    if let Some(path) = std::env::var_os("PATH") {
        for d in std::env::split_paths(&path) {
            let c = d.join("malleus");
            if c.is_absolute() && fs::canonicalize(&c).ok().as_deref() == Some(real.as_path()) {
                return Ok(c);
            }
        }
    }
    Ok(real)
}

fn is_loopback(host: &str) -> bool {
    host == "localhost" || host.parse::<std::net::IpAddr>().is_ok_and(|a| a.is_loopback())
}

fn random_key() -> Result<String> {
    let mut b = [0u8; 24];
    fs::File::open("/dev/urandom")?.read_exact(&mut b)?;
    Ok(b.iter().map(|x| format!("{x:02x}")).collect())
}

/// Ends the process in a shell running `script` with `args` as `$1`, `$2`, ...: the values never become shell text.
/// An exec, not a child process, for the reason of `foreign_unit`.
fn exec_sh(script: &str, args: &[&str]) -> Result<()> {
    let err = Command::new("/bin/sh")
        .arg("-c")
        .arg(script)
        .arg("malleus")
        .args(args)
        .exec();
    Err(err).context("cannot run /bin/sh for systemctl")
}

fn lingering() -> bool {
    std::env::var("USER").is_ok_and(|u| Path::new("/var/lib/systemd/linger").join(u).exists())
}

/// The service runs as this user: say now, not in the journal, when it cannot open the GPU.
fn warn_gpu_access() {
    if malleus_device::active() == malleus_device::Kind::Cpu {
        return;
    }
    let ok = |p: &str| fs::OpenOptions::new().read(true).write(true).open(p).is_ok();
    let render = fs::read_dir("/dev/dri")
        .into_iter()
        .flatten()
        .flatten()
        .any(|e| e.file_name().to_string_lossy().starts_with("renderD") && ok(&e.path().to_string_lossy()));
    if !ok("/dev/kfd") || !render {
        println!(
            "warning: this user cannot open /dev/kfd or a /dev/dri/renderD* node; add it to the groups that own \
             them (`sudo usermod -aG render,video $USER`, then log in again)"
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn opts(host: &str) -> Install {
        Install {
            name: "malleus".into(),
            models_dir: "/m".into(),
            host: host.into(),
            port: 8090,
            api_key: None,
            ctx: None,
            force: false,
            no_start: false,
        }
    }

    #[test]
    fn loopback_hosts() {
        assert!(is_loopback("127.0.0.1") && is_loopback("::1") && is_loopback("localhost"));
        assert!(!is_loopback("0.0.0.0") && !is_loopback("192.168.1.2"));
    }

    #[test]
    fn env_has_the_settings_and_a_key_only_when_given() {
        let e = render_env(&opts("127.0.0.1"), None);
        assert!(e.contains("MALLEUS_MODELS_DIR=/m\n") && e.contains("MALLEUS_HOST=127.0.0.1\n"));
        assert!(e.contains("#MALLEUS_API_KEY=\n"));
        let e = render_env(&opts("0.0.0.0"), Some("k"));
        assert!(e.contains("\nMALLEUS_API_KEY=k\n"));
    }

    #[test]
    fn unit_runs_serve_from_the_given_path_and_refuses_odd_ones() {
        let u = render_unit(Path::new("/home/a b/.local/bin/malleus"), "malleus").unwrap();
        assert!(u.starts_with(MARK));
        assert!(u.contains("ExecStart=\"/home/a b/.local/bin/malleus\" serve\n"));
        assert!(u.contains("EnvironmentFile=%E/malleus/malleus.env\n"));
        assert!(render_unit(Path::new("/x%y/malleus"), "malleus").is_err());
    }

    #[test]
    fn names_are_plain() {
        assert!(paths("malleus-2").is_ok());
        assert!(paths("../x").is_err() && paths("").is_err() && paths("a b").is_err());
    }

    #[test]
    fn random_keys_differ() {
        let (a, b) = (random_key().unwrap(), random_key().unwrap());
        assert_eq!(a.len(), 48);
        assert_ne!(a, b);
    }
}
