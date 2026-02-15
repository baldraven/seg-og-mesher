-- Lua (keep this comment, it is an indication for editor's 'run' command)

-- Detect OS and set appropriate commands
local is_windows = package.config:sub(1,1) == "\\"
local mkdir_cmd, list_files_cmd

if is_windows then
    mkdir_cmd = "mkdir output\\captures"
    list_files_cmd = "dir input\\2d\\*.obj /b"
else
    mkdir_cmd = "mkdir -p output/captures/"
    list_files_cmd = "ls input/2d/*.obj 2>/dev/null"
end

-- Create output/captures directories if they don't exist
os.execute(mkdir_cmd)

-- Get list of input obj files
local handle = io.popen(list_files_cmd)
local files = {}
if handle then
    for file in handle:lines() do
        -- On Windows, dir returns just the filename; prepend the input path
        if is_windows then
            file = "input\\" .. file
        end
        table.insert(files, file)
    end
    handle:close()
end

-- Process each model
for i, filepath in ipairs(files) do
    -- Get the model name (filename without path and extension)
    local modelname = filepath:match("([^/\\]+)%.obj$")

    print(string.format("Processing %d/%d: %s", i, #files, modelname))

    -- Only need to check if all files exist for the capture

    local sep = is_windows and "\\" or "/"
    local obj_path = "input" .. sep .. "2d" .. sep .. modelname .. ".obj"
    print(obj_path)
    local seg_path = "output" .. sep .. "segmentation" .. sep .. modelname .. ".geogram"
    local mesh_path = "output" .. sep .. "mesh" .. sep .. modelname .. ".geogram"

    local check_obj = io.open(obj_path, "r")
    local check_seg = io.open(seg_path, "r")
    local check_mesh = io.open(mesh_path, "r")

    if check_obj then check_obj:close() end
    if check_seg then check_seg:close() end
    if check_mesh then check_mesh:close() end

    if check_obj and check_seg and check_mesh then
        scene_graph.clear()



        -- Load final mesh (with transparency)
        local mesh = scene_graph.load_object(mesh_path)
        if mesh then
            mesh.shader.mesh_style = "true;0 0 0 1;1"
            mesh.shader.surface_style = "true;0 0 0 0"
        end

        main.draw()
        main.render_area.update()

        -- Load input mesh
        local obj = scene_graph.load_object(obj_path)
        if obj then
            obj.shader.mesh_style = "true;0 0 0 1;1"
        end
        main.draw()
        main.render_area.update()


        -- Load segmentation mesh
        local seg =scene_graph.load_object(seg_path)
        if seg then
            seg.shader.painting = 'ATTRIBUTE'
            seg.shader.attribute = 'facets.label'
            --seg.shader.mesh_style = "true;0 0 0 1;1"
            seg.shader.colormap = "rainbow;true;4;false;false;"
            seg.shader.autorange()
        end
        main.draw()
        main.render_area.update()


        local alt_path = 'output' .. sep .. 'captures' .. sep .. modelname .. '.png'
        print(string.format("  Capturing all meshes together: %s", alt_path))
        main.render_area.snapshot(alt_path)
    else
        print(string.format("  Skipping capture for %s (missing input/seg/mesh)", modelname))
    end
end

print(string.format("\nDone! Processed %d models.", #files))
print("Captures saved to:")
print("  - output/captures/ (all meshes together, final mesh transparent)")
